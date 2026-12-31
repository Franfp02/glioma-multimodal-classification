"""Pipeline de WSI por lotes (reanudable): descarga, control de calidad, Trident con conversión a ``.npy``, copia opcional al NAS y borrado del ``.svs``.

Cada etapa es una función idempotente ``(ctx, batch, slides)`` que solo recibe las láminas sin fallo cuya última etapa
superada es la anterior (:meth:`BatchRecord.at_stage`). Una lámina que falla se registra (``SlideRecord.fail``), no
detiene a las demás y deja el lote fuera de ``CLEANED``. Solo detienen la ejecución los fallos de entorno (disco lleno,
``gdc-client`` ausente, NAS activado y no disponible o lleno): el estado queda guardado y se reanuda con la misma orden.

NAS OPCIONAL (``ctx.nas.enabled``, desactivado por defecto): la etapa ``TRANSFERRED`` se conserva en la máquina de estados
para que el estado sea el mismo con o sin NAS. Sin NAS no copia nada: solo certifica que el ``.h5`` de embeddings existe en
local. Con NAS copia con verificación SHA-256.

Seguridad del borrado: el ``.svs`` de una lámina solo se elimina si (1) está en ``TRANSFERRED``, (2) el ``.npy`` local
existe con K_n >= mínimo, (3) el ``.h5`` local existe y, solo con NAS, todos los destinos existen con el mismo tamaño
(SHA-256 ya verificado al copiar) y (4) la ruta está estrictamente bajo ``paths.wsi_slides_dir``. Sin NAS los embeddings
locales son la única copia: nunca se borran (``.h5`` ni ``.npy``).
"""

from __future__ import annotations

import errno
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from glioma.data.gdc_download import STATUS_OK, GDCDownloader, expected_path
from glioma.data.gdc_manifest import read_gdc_manifest
from glioma.data.wsi_batches import BATCH_MANIFEST_PATTERN
from glioma.data.wsi_state import STAGES, BatchRecord, PipelineState, SlideRecord, stage_index
from glioma.feature_extraction.h5_to_npy import convert_h5_to_npy
from glioma.feature_extraction.nas_transfer import (NASSettings, check_nas_ready, files_for_slide, index_job_files,
                                                    remote_matches, transfer_pairs)
from glioma.feature_extraction.trident_runner import Runner, TridentSettings, expected_feature_path, run_trident
from glioma.feature_extraction.wsi_publish import merge_csv, publish_tables, slide_pairs, write_reports
from glioma.feature_extraction.wsi_qc import QCSettings, inspect_slide, qc_failure_reason, write_qc_table

logger = logging.getLogger(__name__)


@dataclass
class PipelineContext:
    """Dependencias del pipeline (inyectables en pruebas): rutas absolutas, estado, descargador y ajustes."""

    paths: dict[str, Path]
    columns: list[str]
    state: PipelineState
    downloader: GDCDownloader
    trident: TridentSettings
    nas: NASSettings
    qc: QCSettings
    runner: Optional[Runner] = None

    def slide_path(self, slide: SlideRecord) -> Path:
        """Ruta local del ``.svs`` (``<wsi_slides_dir>/<file_id>/<filename>``)."""
        return expected_path(self.paths["wsi_slides_dir"], slide.file_id, slide.filename)

    def job_dir(self, batch: BatchRecord) -> Path:
        """``job_dir`` de Trident del lote (``wsi_trident_cache/batch_XX``)."""
        return self.paths["wsi_trident_cache"] / batch.name

    def batch_file(self, key: str, batch: BatchRecord, pattern: str) -> Path:
        """Archivo por lote bajo la carpeta ``paths[key]`` (``pattern`` con ``{name}``)."""
        return self.paths[key] / pattern.format(name=batch.name)


def remove_slide_file(slides_dir: Path, file_id: str, filename: str) -> bool:
    """Borra ``<slides_dir>/<file_id>/<filename>`` solo si está ESTRICTAMENTE bajo ``slides_dir`` (y no es un enlace).

    Devuelve ``True`` si borró el archivo. Elimina la carpeta ``<file_id>`` únicamente si queda vacía.

    Raises:
        ValueError: Si la ruta se sale de ``slides_dir`` o el nombre no es un nombre de archivo simple.
    """
    if any(part in ("", ".", "..") or "/" in part or "\\" in part for part in (file_id, filename)):
        raise ValueError(f"Componentes de ruta no permitidos para borrar: {file_id!r}, {filename!r}")
    path = expected_path(slides_dir, file_id, filename)
    if path.parent.resolve().parent != Path(slides_dir).resolve():  # además de lo léxico, tras resolver enlaces
        raise ValueError(f"Ruta de borrado fuera de {slides_dir}: {path}")
    if path.is_symlink() or not path.is_file():
        return False
    path.unlink()
    try:
        path.parent.rmdir()
    except OSError:
        pass
    return True


# ------------------------------------------------------------------------------------------------ etapas
def stage_download(ctx: PipelineContext, batch: BatchRecord, slides: list[SlideRecord]) -> None:
    """De ``PENDING`` a ``DOWNLOADED`` con ``GDCDownloader`` (MD5, reanudable, comprueba disco) solo para ``slides``."""
    manifest = read_gdc_manifest(ctx.paths["wsi_batches_dir"] / BATCH_MANIFEST_PATTERN.format(index=batch.index),
                                 ctx.columns)
    wanted = manifest[manifest["id"].isin({s.file_id for s in slides})].reset_index(drop=True)
    result = ctx.downloader.download(wanted)  # InsufficientDiskSpaceError / GDCClientNotFoundError detienen la ejecución (entorno)
    status = dict(zip(result["id"], result["status"]))
    for slide in slides:
        if status.get(slide.file_id) == STATUS_OK:
            slide.advance("DOWNLOADED")
        else:
            slide.fail("DOWNLOADED", f"descarga no verificada por MD5 ({status.get(slide.file_id, 'sin estado')})")


def stage_qc(ctx: PipelineContext, batch: BatchRecord, slides: list[SlideRecord]) -> None:
    """De ``DOWNLOADED`` a ``QC_DONE``, con un análisis exploratorio con OpenSlide; las láminas ilegibles o < 20x se registran como fallidas."""
    rows = []
    for slide in slides:
        row = inspect_slide(ctx.slide_path(slide), ctx.qc)
        reason = qc_failure_reason(row, ctx.qc)
        row.update(batch=batch.name, patient_id=slide.patient_id, file_id=slide.file_id, slide_id=slide.slide_id,
                   qc_pass=reason is None, qc_reason=reason or "")
        rows.append(row)
        if reason is None:
            slide.advance("QC_DONE")
        else:
            slide.fail("QC_DONE", f"QC: {reason}")
    write_qc_table(rows, ctx.batch_file("wsi_qc_dir", batch, "wsi_qc_{name}.csv"))


def stage_process(ctx: PipelineContext, batch: BatchRecord, slides: list[SlideRecord]) -> None:
    """De ``QC_DONE`` a ``PROCESSED`` con Trident (HEST, 20x, 224 px y H-optimus-0) y conversión de ``.h5`` a ``.npy``; registra K_n."""
    job_dir, log = ctx.job_dir(batch), ctx.paths["logs_dir"] / f"03_trident_{batch.name}.log"
    if any(s.attempts for s in slides):  # un reintento parte de cero: una salida previa podría estar truncada
        job_files = index_job_files(job_dir) if job_dir.exists() else []
        for slide in (s for s in slides if s.attempts):
            for stale in files_for_slide(job_files, slide.slide_id):
                stale.unlink()
    code = run_trident(ctx.trident, ctx.paths["wsi_slides_dir"], job_dir, [f"{s.file_id}/{s.filename}" for s in slides],
                       log, ctx.runner)
    for slide in slides:
        h5 = expected_feature_path(ctx.trident, job_dir, slide.slide_id)
        if not h5.is_file():
            slide.fail("PROCESSED", f"Trident (código {code}) no generó {h5.name}; revisa {log.name}")
            continue
        try:
            row = convert_h5_to_npy(h5, ctx.paths["wsi_features_cache"], overwrite=slide.attempts > 0)
        except (ValueError, OSError, KeyError) as exc:
            slide.fail("PROCESSED", f"conversión .h5 -> .npy: {type(exc).__name__}: {exc}")
            continue
        n_patches = int(row["n_patches"])
        if row["status"] == "skipped_empty" or n_patches < ctx.qc.min_patches_per_slide:
            slide.fail("PROCESSED", f"K_n={n_patches} < {ctx.qc.min_patches_per_slide}: sin parches de tejido")
            continue
        slide.n_patches = n_patches
        slide.advance("PROCESSED")


def stage_transfer(ctx: PipelineContext, batch: BatchRecord, slides: list[SlideRecord]) -> None:
    """De ``PROCESSED`` a ``TRANSFERRED``. Con NAS: copia verificada (SHA-256); sin NAS: solo certifica el ``.h5`` local.

    El local se conserva siempre. Un ``.h5`` local ausente es un fallo de lámina en ambos casos.

    Raises:
        NASUnavailableError: Solo con NAS activado, si no existe o no admite escritura (detiene la ejecución: no es un fallo de lámina).
    """
    if ctx.nas.enabled:
        check_nas_ready(ctx.nas.root)
    else:
        logger.info("%s: NAS desactivado; sin copia (los embeddings locales son la única copia)", batch.name)
    job_files, rows = index_job_files(ctx.job_dir(batch)), []
    for slide in slides:
        pairs = slide_pairs(ctx, batch, slide, job_files)
        if not pairs:
            slide.fail("TRANSFERRED", "falta el .h5 de embeddings local")
            continue
        if ctx.nas.enabled:
            try:
                rows += [{"slide_id": slide.slide_id, **r} for r in transfer_pairs(pairs, ctx.nas.chunk_size_bytes)]
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    raise  # NAS lleno: error de entorno
                slide.fail("TRANSFERRED", f"copia al NAS: {type(exc).__name__}: {exc}")
                continue
        slide.advance("TRANSFERRED")
    if rows:
        merge_csv(ctx.batch_file("wsi_transfer_dir", batch, "transfer_manifest_{name}.csv"), rows, "slide_id")


def stage_clean(ctx: PipelineContext, batch: BatchRecord, slides: list[SlideRecord]) -> None:
    """De ``TRANSFERRED`` a ``CLEANED``, con borrado del ``.svs`` de cada lámina solo tras re-verificar los embeddings.

    Siempre exige ``.npy`` local con K_n suficiente y ``.h5`` local; con NAS, además, destinos del NAS idénticos en tamaño.
    """
    job_files = index_job_files(ctx.job_dir(batch))
    for slide in slides:
        npy = ctx.paths["wsi_features_cache"] / f"{slide.slide_id}.npy"
        pairs = slide_pairs(ctx, batch, slide, job_files)  # vacío si falta el .h5 local
        stored = remote_matches(pairs) if ctx.nas.enabled else bool(pairs)
        if not npy.is_file() or (slide.n_patches or 0) < ctx.qc.min_patches_per_slide or not stored:
            where = "(.npy/.h5 local o destino NAS)" if ctx.nas.enabled else "(.npy/.h5 local)"
            slide.fail("CLEANED", f"verificación previa al borrado fallida {where}: se conserva el .svs")
            continue
        remove_slide_file(ctx.paths["wsi_slides_dir"], slide.file_id, slide.filename)
        slide.advance("CLEANED")


STAGE_FUNCS: dict[str, Callable[[PipelineContext, BatchRecord, list[SlideRecord]], None]] = {
    "DOWNLOADED": stage_download, "QC_DONE": stage_qc, "PROCESSED": stage_process, "TRANSFERRED": stage_transfer,
    "CLEANED": stage_clean}


# ------------------------------------------------------------------------------------------------ coordinación
def reconcile_with_disk(ctx: PipelineContext, batch: BatchRecord) -> int:
    """Hace retroceder las láminas cuyo estado guardado ya no se cumple en disco (``.svs`` o ``.npy`` desaparecidos)."""
    changed = 0
    for slide in batch.slides.values():
        path, npy = ctx.slide_path(slide), ctx.paths["wsi_features_cache"] / f"{slide.slide_id}.npy"
        if slide.stage in ("DOWNLOADED", "QC_DONE") and (not path.is_file() or path.stat().st_size != slide.size):
            slide.stage, slide.failure, changed = "PENDING", None, changed + 1
        elif slide.stage in ("PROCESSED", "TRANSFERRED") and not npy.is_file():
            slide.stage, slide.failure, changed = "QC_DONE", None, changed + 1
        else:
            continue
        logger.warning("%s: el disco no cumple el estado guardado; retrocede a %s", slide.slide_id, slide.stage)
    return changed


def run_batch(ctx: PipelineContext, batch: BatchRecord, until: str = "CLEANED") -> None:
    """Avanza el lote etapa a etapa hasta ``until`` (las láminas fallidas se saltan; el estado se guarda tras cada etapa)."""
    reconcile_with_disk(ctx, batch)
    for target in STAGES[1:stage_index(until) + 1]:
        slides = batch.at_stage(STAGES[stage_index(target) - 1])
        if not slides:
            continue
        logger.info("%s -> %s: %d láminas", batch.name, target, len(slides))
        started = time.perf_counter()
        try:
            STAGE_FUNCS[target](ctx, batch, slides)
        finally:
            batch.timings[target] = round(batch.timings.get(target, 0.0) + time.perf_counter() - started, 2)
            ctx.state.save()
        if batch.failed:
            logger.warning("%s: %d láminas fallidas (ver %s)", batch.name, len(batch.failed), ctx.paths["wsi_failed_report"])
    if stage_index(until) >= stage_index("TRANSFERRED"):
        write_reports(ctx)
        if ctx.nas.enabled:  # sin NAS no hay nada que publicar
            publish_tables(ctx, batch)


def run_pipeline(ctx: PipelineContext, batch_indices: Optional[Sequence[int]] = None,
                 until: str = "CLEANED") -> dict[str, Any]:
    """Procesa los lotes seleccionados en orden (reintentando los fallos de ejecuciones anteriores) y devuelve el resumen.

    Los informes se escriben siempre (también si una excepción de entorno detiene la ejecución).
    """
    selected = [b for b in sorted(ctx.state.batches.values(), key=lambda b: b.index)
                if batch_indices is None or b.index in batch_indices]
    retried = ctx.state.retry_failed(b.name for b in selected)
    if retried:
        logger.info("Reintentando %d láminas fallidas de ejecuciones anteriores", retried)
    try:
        for batch in selected:
            run_batch(ctx, batch, until)
    finally:
        ctx.state.save()
        summary = write_reports(ctx)
    return summary
