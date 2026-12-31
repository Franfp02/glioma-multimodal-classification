"""Estado guardado del pipeline WSI por lotes: máquina de estados por lote y por lámina (reanudable).

Estados, en orden estricto: ``PENDING``, ``DOWNLOADED``, ``QC_DONE``, ``PROCESSED``, ``TRANSFERRED`` y ``CLEANED``.

Diseño:

    * La unidad de estado es la LÁMINA (:class:`SlideRecord`). El estado del lote (:class:`BatchRecord`) se DERIVA:
      es ``CLEANED`` solo si todas sus láminas lo son; en otro caso es la etapa mínima alcanzada por alguna lámina.
      Una lámina fallida conserva la última etapa superada y guarda ``failure``: el lote nunca llega a ``CLEANED``.
    * El JSON es un registro de progreso, no la fuente de verdad de los datos: cada etapa vuelve a comprobar en disco
      sus precondiciones (``wsi_pipeline.reconcile_with_disk``) y las operaciones destructivas exigen verificación propia.
    * Escritura atómica (``tmp`` + ``fsync`` + ``os.replace``) y bloqueo exclusivo (``flock``) contra ejecuciones
      simultáneas. Un plan de lotes distinto al guardado detiene la ejecución (:class:`StatePlanMismatchError`).
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Iterable, Optional, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from glioma.data.wsi_batches import WSIBatch

STAGES: tuple[str, ...] = ("PENDING", "DOWNLOADED", "QC_DONE", "PROCESSED", "TRANSFERRED", "CLEANED")
SCHEMA_VERSION: int = 1


class PipelineLockedError(RuntimeError):
    """Otra ejecución del pipeline mantiene el bloqueo del estado."""


class StatePlanMismatchError(ValueError):
    """El plan de lotes actual no coincide con el estado guardado (cohorte, exclusiones o nº de lotes distintos)."""


def stage_index(stage: str) -> int:
    """Posición de ``stage`` en :data:`STAGES` (``ValueError`` si no existe)."""
    return STAGES.index(stage)


def timestamp() -> str:
    """Marca de tiempo local ISO-8601 (segundos)."""
    return time.strftime("%Y-%m-%dT%H:%M:%S")


@dataclass
class SlideRecord:
    """Progreso de una lámina (un ``.svs``).

    Attributes:
        stage: Última etapa SUPERADA con éxito.
        n_patches: K_n (parches de tejido de Trident); ``None`` hasta ``PROCESSED``.
        attempts: Nº de fallos acumulados. ``failure``: ``{stage, error, timestamp}`` del fallo vigente.
        history: Fallos anteriores (se conservan al reintentar).
    """

    file_id: str
    slide_id: str
    patient_id: str
    filename: str
    size: int
    stage: str = "PENDING"
    n_patches: Optional[int] = None
    attempts: int = 0
    failure: Optional[dict[str, Any]] = None
    history: list[dict[str, Any]] = field(default_factory=list)

    def advance(self, stage: str) -> None:
        """Marca ``stage`` como superada y limpia el fallo vigente."""
        self.stage, self.failure = stage, None

    def fail(self, stage: str, error: str) -> None:
        """Registra un fallo en ``stage`` (la lámina conserva su etapa anterior)."""
        self.attempts += 1
        self.failure = {"stage": stage, "error": str(error), "timestamp": timestamp()}


@dataclass
class BatchRecord:
    """Un lote: láminas indexadas por ``file_id`` y tiempos acumulados por etapa (segundos)."""

    name: str
    index: int
    slides: dict[str, SlideRecord] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def stage(self) -> str:
        """``CLEANED`` solo si todas las láminas lo están; si no, la etapa mínima (las fallidas frenan el lote)."""
        return STAGES[min(stage_index(s.stage) for s in self.slides.values())]

    @property
    def failed(self) -> list[SlideRecord]:
        """Láminas con un fallo vigente."""
        return [s for s in self.slides.values() if s.failure]

    def at_stage(self, stage: str) -> list[SlideRecord]:
        """Láminas sin fallo cuya última etapa superada es exactamente ``stage``."""
        return [s for s in self.slides.values() if s.stage == stage and not s.failure]


class PipelineState:
    """Estado de todos los lotes en ``path`` (JSON). Usar :meth:`load` para crear/abrir."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.batches: dict[str, BatchRecord] = {}
        self.created_at = timestamp()

    @classmethod
    def load(cls, path: Path) -> "PipelineState":
        """Abre el estado guardado o devuelve uno vacío si no existe (``ValueError`` si el esquema no coincide)."""
        state = cls(path)
        if not state.path.exists():
            return state
        raw = json.loads(state.path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{state.path.name}: schema_version {raw.get('schema_version')} != {SCHEMA_VERSION}")
        state.created_at = raw["created_at"]
        for name, batch in raw["batches"].items():
            slides = {fid: SlideRecord(**rec) for fid, rec in batch["slides"].items()}
            state.batches[name] = BatchRecord(name, batch["index"], slides, batch.get("timings", {}))
        return state

    def save(self) -> None:
        """Escritura atómica del JSON (nunca queda un estado truncado)."""
        payload = {"schema_version": SCHEMA_VERSION, "created_at": self.created_at, "updated_at": timestamp(),
                   "batches": {n: asdict(b) for n, b in sorted(self.batches.items())}}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.path)

    def sync_with_plan(self, plan: Sequence["WSIBatch"]) -> None:
        """Crea los lotes nuevos (``PENDING``) y valida que los existentes coinciden EXACTAMENTE con el plan.

        Raises:
            StatePlanMismatchError: Lote con otras láminas, lotes guardados que ya no están en el plan, o un
                ``patient_id`` repartido entre lotes (violaría la restricción a nivel de paciente).
        """
        names = {batch.name for batch in plan}
        stale = sorted(set(self.batches) - names)
        if stale:
            raise StatePlanMismatchError(f"Lotes del estado ausentes del plan: {stale}. Si cambiaste la cohorte o el "
                                         f"nº de lotes, archiva {self.path.name} y empieza de nuevo.")
        for batch in plan:
            frame = batch.manifest
            if batch.name in self.batches:
                if set(self.batches[batch.name].slides) != set(frame["id"]):
                    raise StatePlanMismatchError(f"{batch.name}: las láminas del plan difieren del estado guardado. "
                                                 f"Archiva {self.path.name} si el cambio es intencionado.")
                continue
            slides = {r.id: SlideRecord(r.id, Path(r.filename).stem, r.patient_id, r.filename, int(r.size))
                      for r in frame.itertuples()}
            self.batches[batch.name] = BatchRecord(batch.name, batch.index, slides)
        owner: dict[str, str] = {}
        for record in self.batches.values():
            for slide in record.slides.values():
                if owner.setdefault(slide.patient_id, record.name) != record.name:
                    raise StatePlanMismatchError(f"{slide.patient_id} aparece en {owner[slide.patient_id]} y {record.name}")

    def retry_failed(self, names: Optional[Iterable[str]] = None) -> int:
        """Limpia los fallos vigentes (se guardan en ``history``) para reintentarlos; devuelve cuántos eran.

        Args:
            names: Lotes a reintentar (por defecto, todos).
        """
        count, selected = 0, set(self.batches if names is None else names)
        for batch in (b for n, b in self.batches.items() if n in selected):
            for slide in batch.failed:
                slide.history.append(slide.failure)  # type: ignore[arg-type]
                slide.failure = None
                count += 1
        return count


class PipelineLock:
    """Bloqueo exclusivo no bloqueante sobre ``<estado>.lock`` (``PipelineLockedError`` si ya está tomado)."""

    def __init__(self, state_path: Path) -> None:
        self.path = Path(state_path).with_suffix(".lock")
        self._handle: Optional[Any] = None

    def __enter__(self) -> "PipelineLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w")
        try:
            fcntl.flock(self._handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._handle.close()
            raise PipelineLockedError(f"Otra ejecución mantiene el bloqueo {self.path}") from exc
        self._handle.write(str(os.getpid()))
        self._handle.flush()
        return self

    def __exit__(self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException],
                 tb: Optional[TracebackType]) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle, fcntl.LOCK_UN)
            self._handle.close()
