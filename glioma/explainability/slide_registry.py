"""Registro de láminas explicables: del ``slide_id`` a su manifiesto GDC, lote de Trident, contorno HEST, embeddings de referencia y caché ``.svs``.

Reutiliza los artefactos del pipeline: ``wsi_patch_counts.csv`` (``slide_id``, ``file_id``, lote ``batch_0X``, etapa), el manifiesto de la
cohorte (``id, filename, md5, size, state``), ``patient_splits.csv`` (``split``, ``Clase_Molecular``) y
:class:`glioma.data.gdc_download.GDCDownloader` para la descarga bajo demanda a ``data/explainability/wsis/<slide_id>.svs``.

Uso del conjunto de prueba independiente: SOLO para explicar a posteriori el ABMIL ya congelado; :func:`resolve_slide` rechaza láminas que no sean de ``split == 'test'``.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import pandas as pd

from glioma.data.development import read_patient_splits
from glioma.data.final_cohort import VALID_STAGES
from glioma.data.gdc_download import STATUS_OK, GDCDownloader, expected_path
from glioma.data.gdc_manifest import read_gdc_manifest
from glioma.utils.config import load_config

logger = logging.getLogger(__name__)
TEST_SPLIT: str = "test"
STAGING_PREFIX: str = ".staging_"
Downloader = Callable[[Path], Any]


@dataclass(frozen=True)
class SlideRecord:
    """Una lámina del pipeline con todas las rutas necesarias para explicarla."""

    slide_id: str
    patient_id: str
    file_id: str
    filename: str
    md5: str
    size: int
    batch: str
    n_patches: int
    stage: str
    molecular_class: str
    split: str
    geojson_path: Path
    features_path: Path
    coords_path: Path
    svs_path: Path

    @property
    def short_id(self) -> str:
        """``slide_id`` sin el UUID final (p. ej. ``TCGA-02-0003-01Z-00-DX1``)."""
        return self.slide_id.split(".")[0]

    def manifest_frame(self, columns: list[str]) -> pd.DataFrame:
        """Manifiesto GDC de una sola fila (columnas oficiales) para :class:`GDCDownloader`."""
        values = {"id": self.file_id, "filename": self.filename, "md5": self.md5, "size": self.size, "state": "released"}
        return pd.DataFrame([{c: values[c] for c in columns}])


def load_registry(paths: Mapping[str, Path]) -> list[SlideRecord]:
    """Todas las láminas con embeddings válidos (``VALID_STAGES``) de la cohorte multimodal, con su partición y clase molecular.

    Raises:
        FileNotFoundError: Si falta alguna tabla del pipeline.
        ValueError: Si una lámina de ``wsi_patch_counts.csv`` no está en el manifiesto de cohorte.
    """
    splits = read_patient_splits(paths).set_index("patient_id")
    counts = pd.read_csv(paths["wsi_patch_counts"], dtype={"patient_id": str, "file_id": str, "slide_id": str})
    counts = counts[counts["stage"].isin(VALID_STAGES) & counts["patient_id"].isin(splits.index)]
    columns = list(load_config("global")["tcga_download"]["manifest_columns"])
    manifest = read_gdc_manifest(Path(paths["wsi_manifest_cohort"]), columns).set_index("id")
    missing = sorted(set(counts["file_id"]) - set(manifest.index))
    if missing:
        raise ValueError(f"{len(missing)} láminas de wsi_patch_counts.csv ausentes del manifiesto de cohorte, p. ej. {missing[:3]}")
    records = []
    for row in counts.itertuples():
        entry = manifest.loc[row.file_id]
        records.append(SlideRecord(
            row.slide_id, row.patient_id, row.file_id, entry["filename"], entry["md5"], int(entry["size"]), row.batch, int(row.n_patches), row.stage,
            splits.loc[row.patient_id, "Clase_Molecular"], splits.loc[row.patient_id, "split"],
            Path(paths["wsi_trident_cache"]) / row.batch / "contours_geojson" / f"{row.slide_id}.geojson",
            Path(paths["wsi_features_cache"]) / f"{row.slide_id}.npy", Path(paths["wsi_features_cache"]) / f"{row.slide_id}_coords.npy",
            Path(paths["explainability_wsis_dir"]) / f"{row.slide_id}.svs"))
    logger.info("Registro: %d láminas válidas (%d de test)", len(records), sum(r.split == TEST_SPLIT for r in records))
    return records


def resolve_slide(records: list[SlideRecord], query: str) -> SlideRecord:
    """Lámina de test que corresponde a ``query`` (``slide_id`` completo, prefijo tipo ``...-DX1`` o ``patient_id``).

    Un ``patient_id`` con varias láminas se resuelve a la ``DX1`` o, si no existe, a la de mayor número de parches.

    Raises:
        ValueError: Si no hay coincidencias, la consulta es ambigua o la lámina NO pertenece al conjunto de prueba independiente.
    """
    exact = [r for r in records if r.slide_id == query]
    matches = exact or [r for r in records if r.slide_id.startswith(query)] or [r for r in records if r.patient_id == query]
    if not matches:
        raise ValueError(f"'{query}' no es un slide_id ni un patient_id con embeddings válidos")
    if len(matches) > 1:
        dx1 = [r for r in matches if "-DX1." in r.slide_id]
        ranked = dx1 or sorted(matches, key=lambda r: -r.n_patches)
        if len(dx1) > 1 or (not dx1 and ranked[0].n_patches == ranked[1].n_patches):
            raise ValueError(f"'{query}' es ambiguo: {[r.slide_id for r in matches]}")
        matches = ranked
    record = matches[0]
    if record.split != TEST_SPLIT:
        raise ValueError(f"{record.slide_id} es de split='{record.split}': la explicabilidad solo usa el conjunto de prueba independiente (post-hoc, modelo congelado)")
    return record


def ensure_slide(record: SlideRecord, downloader_factory: Optional[Downloader] = None, verify_cached_md5: bool = False) -> Path:
    """Garantiza ``data/explainability/wsis/<slide_id>.svs`` (caché oficial): lo reutiliza o lo descarga con ``GDCDownloader`` (MD5 verificado).

    La descarga va a un directorio temporal (``.staging_<file_id>/``) junto a la caché y el archivo se mueve atómicamente tras verificar el MD5; el directorio temporal completo
    (``shutil.rmtree``, también si falla) se elimina siempre. NUNCA se borra ni sobrescribe un ``.svs``.

    Raises:
        ValueError: Si el archivo en caché no tiene el tamaño del manifiesto (incompleto) o la descarga no queda verificada.
    """
    cache = record.svs_path
    if cache.is_file():
        if cache.stat().st_size != record.size:
            raise ValueError(f"{cache} mide {cache.stat().st_size} B y el manifiesto {record.size} B: archivo incompleto (no se borra; revísalo)")
        if verify_cached_md5:
            from glioma.data.gdc_download import md5_of

            if md5_of(cache) != record.md5:
                raise ValueError(f"{cache}: MD5 distinto del manifiesto")
        logger.info("%s ya está en caché (%.1f MB)", record.short_id, record.size / 1e6)
        return cache
    staging = cache.parent / f"{STAGING_PREFIX}{record.file_id}"
    remove_staging(staging)                                                  # nunca se parte de un directorio temporal a medias de una ejecución interrumpida
    factory = downloader_factory or (lambda out_dir: GDCDownloader(out_dir))
    columns = list(load_config("global")["tcga_download"]["manifest_columns"])
    logger.info("Descargando %s (%.1f MB) desde GDC a %s", record.short_id, record.size / 1e6, staging)
    try:
        status = factory(staging).download(record.manifest_frame(columns))
        if list(status["status"]) != [STATUS_OK]:
            raise ValueError(f"Descarga de {record.slide_id} sin verificar: {list(status['status'])}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        os.replace(expected_path(staging, record.file_id, record.filename), cache)       # atómico: mismo sistema de archivos que la caché
    finally:
        remove_staging(staging)                                              # incluye los logs que deja gdc-client (<file_id>/logs/*.parcel)
    logger.info("%s guardada en %s", record.short_id, cache)
    return cache


def remove_staging(staging: Path) -> None:
    """Elimina por completo una carpeta ``.staging_<file_id>`` (con los logs auxiliares de ``gdc-client``); no falla si no existe ni si algún archivo no se puede borrar (solo avisa).
    """
    shutil.rmtree(staging, ignore_errors=True)
    if Path(staging).exists():
        logger.warning("No se pudo eliminar por completo %s (permisos?)", staging)


def clean_orphan_staging(wsis_dir: Path) -> list[Path]:
    """Elimina todas las carpetas ``.staging_*`` huérfanas de ``wsis_dir`` (ejecuciones interrumpidas) y devuelve las que había.

    Los ``.svs`` de la caché NO se tocan. No lanzar dos descargas (``09b``) a la vez sobre la misma caché: una borraría el directorio temporal de la otra.
    """
    wsis_dir = Path(wsis_dir)
    orphans = sorted(p for p in wsis_dir.glob(f"{STAGING_PREFIX}*") if p.is_dir()) if wsis_dir.is_dir() else []
    for orphan in orphans:
        remove_staging(orphan)
    if orphans:
        logger.info("Limpieza preventiva: %d carpeta(s) %s* huérfana(s) eliminada(s) de %s", len(orphans), STAGING_PREFIX, wsis_dir)
    return orphans
