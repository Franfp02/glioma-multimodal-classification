"""Lotes de descarga WSI a nivel de paciente (control de disco: se descarga y procesa un lote cada vez).

RESTRICCIÓN ESTRICTA: todas las láminas de un ``patient_id`` van al MISMO lote. El reparto es determinista y equilibra
los bytes por lote (greedy: pacientes de mayor a menor tamaño, siempre al lote menos cargado; empates por índice).

:func:`iter_patient_batches` es un generador (un lote en memoria cada vez); :func:`write_batch_plan` guarda un manifiesto
GDC por lote y la tabla ``file_id, patient_id, batch, size``; :func:`build_wsi_batch_plan` encadena todo el flujo
(lectura, filtrado de cohorte, lotes) a partir de las rutas de ``config_global.yaml``.
"""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import pandas as pd

from glioma.data.gdc_manifest import read_gdc_file_map, read_gdc_manifest, write_gdc_manifest
from glioma.data.wsi_cohort import (WSI_FILE_MAP_COLUMNS, build_wsi_cohort_manifest, read_cohort_patients,
                                    read_excluded_patients)
from glioma.utils.config import ROOT_DIR, load_config

logger = logging.getLogger(__name__)

BATCH_MANIFEST_PATTERN: str = "batch_{index:02d}_manifest.txt"


@dataclass(frozen=True)
class WSIBatch:
    """Un lote de descarga: pacientes completos y su manifiesto (columnas del manifiesto + ``patient_id``...)."""

    index: int  # 1-based
    patient_ids: tuple[str, ...]
    manifest: pd.DataFrame
    total_bytes: int

    @property
    def name(self) -> str:
        return f"batch_{self.index:02d}"


def batching_settings() -> dict[str, Any]:
    """``tcga_download.wsi_download_batching`` de la config global (exige ``batch_by_patient: true``).

    Raises:
        ValueError: Si ``batch_by_patient`` es falso (separar pacientes entre lotes no está permitido).
    """
    settings = dict(load_config("global")["tcga_download"]["wsi_download_batching"])
    if not settings.get("batch_by_patient", True):
        raise ValueError("wsi_download_batching.batch_by_patient debe ser true: un paciente no puede repartirse en lotes")
    return settings


def assign_patient_batches(frame: pd.DataFrame, num_batches: int) -> dict[str, int]:
    """Asigna cada ``patient_id`` a un lote (1..n) equilibrando bytes; determinista.

    Si hay menos pacientes que lotes, se reduce ``num_batches`` (nunca hay lotes vacíos).

    Raises:
        ValueError: Si ``num_batches < 1`` o ``frame`` está vacío.
    """
    if num_batches < 1 or frame.empty:
        raise ValueError("num_batches debe ser >= 1 y el manifiesto no puede estar vacío")
    totals = frame.groupby("patient_id")["size"].sum()
    n = min(num_batches, len(totals))
    if n < num_batches:
        logger.warning("Solo hay %d pacientes: se usan %d lotes (pedidos %d)", len(totals), n, num_batches)
    heap = [(0, i) for i in range(n)]
    heapq.heapify(heap)
    assignment: dict[str, int] = {}
    for patient, size in sorted(totals.items(), key=lambda kv: (-int(kv[1]), kv[0])):
        load, i = heapq.heappop(heap)
        assignment[patient] = i + 1
        heapq.heappush(heap, (load + int(size), i))
    return assignment


def iter_patient_batches(frame: pd.DataFrame, num_batches: int) -> Iterator[WSIBatch]:
    """Cede los lotes de uno en uno (índice ascendente) sin separar nunca a un paciente.

    Raises:
        ValueError: Si el reparto incumpliese la restricción (paciente en varios lotes o lote vacío).
    """
    assignment = assign_patient_batches(frame, num_batches)
    table = frame.assign(batch=frame["patient_id"].map(assignment))
    ids = sorted(set(assignment.values()))
    if table["batch"].isna().any() or (table.groupby("patient_id")["batch"].nunique() != 1).any() or \
            ids != list(range(1, len(ids) + 1)):
        raise ValueError("Reparto de lotes inválido: paciente repartido entre lotes o lote vacío")
    for index in ids:
        part = table[table["batch"] == index].reset_index(drop=True)
        yield WSIBatch(index=index, patient_ids=tuple(sorted(part["patient_id"].unique())), manifest=part,
                       total_bytes=int(part["size"].sum()))


def write_batch_plan(frame: pd.DataFrame, num_batches: int, columns: Sequence[str], batches_dir: Path,
                     table_path: Path) -> list[WSIBatch]:
    """Escribe ``batch_XX_manifest.txt`` (5 columnas) por lote y ``wsi_batches.csv``; devuelve los lotes.

    Los manifiestos de planes anteriores en ``batches_dir`` que ya no correspondan se eliminan.
    """
    batches_dir = Path(batches_dir)
    batches_dir.mkdir(parents=True, exist_ok=True)
    batches: list[WSIBatch] = []
    for batch in iter_patient_batches(frame, num_batches):
        write_gdc_manifest(batch.manifest, columns, batches_dir / BATCH_MANIFEST_PATTERN.format(index=batch.index))
        logger.info("%s: %d pacientes | %d láminas | %.1f GB", batch.name, len(batch.patient_ids), len(batch.manifest),
                    batch.total_bytes / 1e9)
        batches.append(batch)
    current = {BATCH_MANIFEST_PATTERN.format(index=b.index) for b in batches}
    for stale in batches_dir.glob("batch_*_manifest.txt"):
        if stale.name not in current:
            stale.unlink()
            logger.info("Eliminado manifiesto de lote obsoleto: %s", stale.name)
    table = pd.concat([b.manifest[["id", "patient_id", "batch", "size"]] for b in batches]).rename(
        columns={"id": "file_id"}).sort_values(["batch", "patient_id", "file_id"])
    Path(table_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    return batches


def build_wsi_batch_plan(root: Path = ROOT_DIR, num_batches: Optional[int] = None) -> list[WSIBatch]:
    """Flujo completo: del manifiesto candidato a la cohorte válida (tras restar las exclusiones del EDA) y de esta a los lotes por paciente.

    Escribe ``wsi_manifest_cohort.txt``, ``batches/batch_XX_manifest.txt`` y ``wsi_batches.csv`` (rutas de
    ``config_global.yaml``). No descarga nada ni modifica los manifiestos candidatos.
    """
    cfg = load_config("global")
    paths = {key: Path(root) / value for key, value in cfg["paths"].items()}
    columns = cfg["tcga_download"]["manifest_columns"]
    settings = batching_settings()
    manifest = read_gdc_manifest(paths["wsi_manifest"], columns)
    file_map = read_gdc_file_map(paths["wsi_file_map"], WSI_FILE_MAP_COLUMNS)
    frame, _ = build_wsi_cohort_manifest(manifest, file_map, read_cohort_patients(paths["processed_splits"]),
                                         read_excluded_patients(paths["wsi_excluded_patients"]))
    write_gdc_manifest(frame, columns, paths["wsi_manifest_cohort"])
    count = num_batches or (int(settings["num_batches"]) if settings.get("enabled", True) else 1)
    return write_batch_plan(frame, count, columns, paths["wsi_batches_dir"], paths["wsi_batches_table"])
