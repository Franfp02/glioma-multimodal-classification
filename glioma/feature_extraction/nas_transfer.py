"""Transferencia verificada al NAS (OPCIONAL, ``pipeline.nas.enabled``) de los artefactos de Trident y las tablas WSI.

El NAS está desactivado por defecto; se activa con ``enabled: true`` en ``config_wsi.yaml`` o con ``--nas`` /
``--nas-root`` en ``scripts/03_wsi_download_and_trident.py``. Este módulo no decide si se usa: solo ofrece las
operaciones (el pipeline las invoca únicamente con ``NASSettings.enabled``).

Garantías:

    * Copia atómica: escritura en ``<destino>.part``, relectura del destino, comparación de su SHA-256 con el del origen y ``os.replace``.
      Nunca queda un archivo truncado ni sin verificar con el nombre definitivo.
    * Idempotente: un destino con el mismo tamaño y SHA-256 se omite (``action="skipped"``).
    * Los archivos locales nunca se tocan (los embeddings ``.h5`` y ``.npy`` se conservan en local; se copian al NAS).

Diseño del NAS (``<root>/<subdir>``): ``trident/batch_XX/<ruta dentro de job_dir>`` (contornos, parches y ``.h5`` de
H-optimus-0), ``features_npy/`` (opcional, ``copy_npy``), ``tables/`` (QC, K_n, informe de fallos, estado).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from glioma.utils.config import load_config, resolve_path
from glioma.utils.integrity import file_sha256 as sha256_of  # noqa: F401  (nombre público usado por los consumidores del módulo)

logger = logging.getLogger(__name__)

NAS_ENV_VAR: str = "GLIOMA_NAS_ROOT"
IGNORED_SUFFIXES: tuple[str, ...] = (".lock", ".tmp", ".part")
SEPARATORS: str = "._"  # un nombre de Trident es <slide_id> + ('.' | '_') + sufijo


class NASUnavailableError(OSError):
    """El NAS no existe o no admite escritura verificada."""


@dataclass(frozen=True)
class NASSettings:
    """Ubicación y opciones de copia en el NAS (``paths.nas_root`` y sección ``pipeline.nas`` de ``config_wsi.yaml``).

    ``enabled=False`` (por defecto) desactiva el NAS por completo: no se comprueba, no se copia nada y el ``.svs`` se
    borra tras verificar solo los embeddings locales.
    """

    root: Path
    enabled: bool = False
    subdir: str = "glioma_multimodal/wsi"
    copy_npy: bool = False
    chunk_size_bytes: int = 8 << 20

    @classmethod
    def from_config(cls, root_override: Optional[Path] = None, enabled: Optional[bool] = None) -> "NASSettings":
        """Construye los ajustes.

        Args:
            root_override: Raíz del NAS. Prioridad: argumento > variable ``GLIOMA_NAS_ROOT`` > ``paths.nas_root``.
            enabled: ``True``/``False`` fuerzan el NAS; ``None`` usa ``pipeline.nas.enabled`` de ``config_wsi.yaml``.
        """
        raw = root_override or os.environ.get(NAS_ENV_VAR) or load_config("global")["paths"]["nas_root"]
        values = dict(load_config("wsi")["pipeline"]["nas"])
        if enabled is not None:
            values["enabled"] = enabled
        return cls(root=resolve_path(raw), **values)

    @property
    def base(self) -> Path:
        """Carpeta del proyecto en el NAS."""
        return self.root / self.subdir


def check_nas_ready(root: Path, project_root: Optional[Path] = None) -> list[str]:
    """Comprueba que ``root`` existe y admite escribir, fsync, releer y borrar. Devuelve avisos (no bloqueantes).

    Raises:
        NASUnavailableError: Si no es un directorio o la prueba de escritura falla.
    """
    root = Path(root)
    if not root.is_dir():
        raise NASUnavailableError(f"El NAS no está disponible: {root} no existe o no es un directorio")
    probe, token = root / f".glioma_probe_{os.getpid()}", b"glioma-nas-probe"
    try:
        with probe.open("wb") as handle:
            handle.write(token)
            handle.flush()
            os.fsync(handle.fileno())
        ok = probe.read_bytes() == token
        probe.unlink()
    except OSError as exc:
        raise NASUnavailableError(f"El NAS {root} no admite escritura: {exc}") from exc
    if not ok:
        raise NASUnavailableError(f"El NAS {root} devolvió datos distintos a los escritos")
    warnings: list[str] = []
    try:
        same_device = project_root is not None and os.stat(root).st_dev == os.stat(project_root).st_dev
    except OSError:  # project_root aún no existe: sin aviso
        same_device = False
    if same_device:
        warnings.append(f"{root} está en el MISMO dispositivo que el proyecto: no es almacenamiento secundario")
    return warnings


def copy_verified(src: Path, dst: Path, chunk_size: int = 8 << 20) -> dict[str, Any]:
    """Copia ``src`` en ``dst`` verificando SHA-256 del destino ya escrito.

    Returns:
        ``{"size", "sha256", "action"}`` con ``action`` en ``copied`` | ``skipped``.

    Raises:
        OSError: Si el destino no coincide con el origen (el ``.part`` se elimina) o falla la escritura.
    """
    src, dst = Path(src), Path(dst)
    size, digest = src.stat().st_size, sha256_of(src, chunk_size)
    if dst.is_file() and dst.stat().st_size == size and sha256_of(dst, chunk_size) == digest:
        return {"size": size, "sha256": digest, "action": "skipped"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    try:
        with src.open("rb") as fin, part.open("wb") as fout:
            for block in iter(lambda: fin.read(chunk_size), b""):
                fout.write(block)
            fout.flush()
            os.fsync(fout.fileno())
        if part.stat().st_size != size or sha256_of(part, chunk_size) != digest:
            raise OSError(f"Verificación SHA-256 fallida al copiar {src.name} a {dst}")
        os.replace(part, dst)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {"size": size, "sha256": digest, "action": "copied"}


def index_job_files(job_dir: Path) -> list[Path]:
    """Todos los archivos de ``job_dir`` (salida de Trident de un lote), sin ``.lock``/``.tmp``/``.part``."""
    return sorted(p for p in Path(job_dir).rglob("*") if p.is_file() and not p.name.endswith(IGNORED_SUFFIXES))


def files_for_slide(job_files: Sequence[Path], slide_id: str) -> list[Path]:
    """Archivos de Trident de una lámina: nombre = ``slide_id`` + (``.`` | ``_``) + sufijo."""
    return [p for p in job_files if p.name.startswith(slide_id) and p.name[len(slide_id):len(slide_id) + 1] in SEPARATORS]


def slide_transfer_pairs(settings: NASSettings, batch_name: str, job_dir: Path, job_files: Sequence[Path],
                         slide_id: str, features_dir: Path) -> list[tuple[Path, Path]]:
    """Pares ``(origen local, destino NAS)`` de una lámina: artefactos de Trident y, si ``copy_npy``, los ``.npy``."""
    pairs = [(p, settings.base / "trident" / batch_name / p.relative_to(job_dir))
             for p in files_for_slide(job_files, slide_id)]
    if settings.copy_npy:
        pairs += [(p, settings.base / "features_npy" / p.name)
                  for p in (Path(features_dir) / f"{slide_id}.npy", Path(features_dir) / f"{slide_id}_coords.npy")
                  if p.is_file()]
    return pairs


def transfer_pairs(pairs: Sequence[tuple[Path, Path]], chunk_size: int = 8 << 20) -> list[dict[str, Any]]:
    """Copia verificada de cada par; devuelve filas ``{src, dst, size, sha256, action}``."""
    return [{"src": str(s), "dst": str(d), **copy_verified(s, d, chunk_size)} for s, d in pairs]


def remote_matches(pairs: Sequence[tuple[Path, Path]]) -> bool:
    """``True`` si todos los destinos existen y miden lo mismo que su origen (comprobación previa a borrar)."""
    return bool(pairs) and all(d.is_file() and s.is_file() and d.stat().st_size == s.stat().st_size for s, d in pairs)


def sync_tables(settings: NASSettings, files: Sequence[Path]) -> int:
    """Copia verificada de tablas/estado a ``<base>/tables/`` (se sobrescriben si cambian). Devuelve cuántas existen."""
    done = 0
    for path in files:
        if Path(path).is_file():
            copy_verified(path, settings.base / "tables" / Path(path).name, settings.chunk_size_bytes)
            done += 1
    return done
