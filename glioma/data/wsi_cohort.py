"""Cohorte de descarga WSI: manifiesto candidato ∩ cohorte válida de transcriptómica − exclusiones del EDA.

Entradas:

    * ``wsi_candidate_manifest.txt`` + ``wsi_candidate_file_map.csv`` (script 00; no se modifican).
    * ``patient_splits.csv``: cohorte multimodal válida (``patient_id``).
    * Opcional, salida del EDA transcriptómico: CSV de pacientes excluidos (``paths.wsi_excluded_patients``) con la
      columna obligatoria ``patient_id`` y, opcionalmente, ``reason`` o ``filter_failed`` (salida de
      ``scripts/02_eda_transcriptomics.py``: ``outliers_transcriptomica_train.csv``; se usa como motivo). Si el fichero
      no existe (el EDA aún no se ha ejecutado) se avisa y no se excluye a nadie más.

Todas las láminas de un paciente descartado se eliminan del manifiesto resultante. Es un filtro en memoria: nunca se
borran los manifiestos de entrada ni archivos ya descargados.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

logger = logging.getLogger(__name__)

WSI_FILE_MAP_COLUMNS: tuple[str, ...] = ("file_id", "patient_id", "sample_barcode")
PATIENT_ID_LENGTH: int = 12  # TCGA-XX-XXXX
EXCLUDED_COLUMNS: tuple[str, ...] = ("patient_id", "reason")


@dataclass(frozen=True)
class CohortReport:
    """Resumen del filtrado (para el log y la trazabilidad)."""

    files_in: int
    patients_in: int
    files_out: int
    patients_out: int
    bytes_out: int
    outside_cohort: list[str] = field(default_factory=list)
    excluded_applied: list[str] = field(default_factory=list)
    excluded_unknown: list[str] = field(default_factory=list)


def read_cohort_patients(splits_path: Path) -> list[str]:
    """``patient_id`` de la cohorte válida (``patient_splits.csv``), únicos y de 12 caracteres.

    Raises:
        FileNotFoundError: Si no existe el fichero.
        ValueError: Si falta ``patient_id``, hay repetidos o longitudes inválidas.
    """
    path = Path(splits_path)
    if not path.exists():
        raise FileNotFoundError(f"No existe la cohorte válida: {path}")
    ids = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "patient_id" not in ids.columns:
        raise ValueError(f"{path.name}: falta la columna 'patient_id'")
    values = ids["patient_id"].str.strip()
    if values.duplicated().any() or (values.str.len() != PATIENT_ID_LENGTH).any():
        raise ValueError(f"{path.name}: 'patient_id' repetidos o distintos de {PATIENT_ID_LENGTH} caracteres")
    return values.tolist()


def read_excluded_patients(path: Optional[Path]) -> pd.DataFrame:
    """Pacientes excluidos por el EDA (``patient_id`` [, ``reason``]); vacío si ``path`` no existe o es ``None``.

    Raises:
        ValueError: Si el CSV existe pero no tiene ``patient_id`` o contiene identificadores inválidos.
    """
    if path is None or not Path(path).exists():
        logger.warning("Sin lista de exclusiones del EDA (%s): no se excluye a ningún paciente adicional", path)
        return pd.DataFrame({c: pd.Series(dtype=str) for c in EXCLUDED_COLUMNS})
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "patient_id" not in frame.columns:
        raise ValueError(f"{Path(path).name}: falta la columna 'patient_id'")
    frame["patient_id"] = frame["patient_id"].str.strip()
    if (frame["patient_id"].str.len() != PATIENT_ID_LENGTH).any():
        raise ValueError(f"{Path(path).name}: 'patient_id' distintos de {PATIENT_ID_LENGTH} caracteres")
    if "reason" not in frame.columns:
        frame["reason"] = frame["filter_failed"] if "filter_failed" in frame.columns else ""
    frame = frame[list(EXCLUDED_COLUMNS)].drop_duplicates("patient_id").reset_index(drop=True)
    logger.info("Exclusiones del EDA: %d pacientes (%s)", len(frame), Path(path).name)
    return frame


def build_wsi_cohort_manifest(manifest: pd.DataFrame, file_map: pd.DataFrame, cohort_patients: Iterable[str],
                              excluded: Optional[pd.DataFrame] = None) -> tuple[pd.DataFrame, CohortReport]:
    """Manifiesto WSI restringido a la cohorte válida y sin pacientes excluidos.

    Args:
        manifest: Manifiesto candidato (5 columnas oficiales, ``size`` entero).
        file_map: Mapeo ``file_id``-``patient_id``-``sample_barcode`` (1:1 con el manifiesto).
        cohort_patients: ``patient_id`` válidos (``patient_splits.csv``).
        excluded: Salida de :func:`read_excluded_patients` (``None`` = ninguno).

    Returns:
        ``(frame, report)``; ``frame`` = columnas del manifiesto + ``patient_id`` + ``sample_barcode``,
        ordenado por ``patient_id`` e ``id``.

    Raises:
        ValueError: Archivos sin mapeo, barcode incoherente con ``patient_id``, pacientes de la cohorte (no excluidos)
            sin ninguna WSI, o resultado vacío.
    """
    unmapped = set(manifest["id"]) - set(file_map["file_id"])
    if unmapped:
        raise ValueError(f"{len(unmapped)} láminas del manifiesto sin mapeo (ej.: {sorted(unmapped)[:3]})")
    merged = manifest.merge(file_map[list(WSI_FILE_MAP_COLUMNS)], left_on="id", right_on="file_id", how="left",
                            validate="one_to_one").drop(columns="file_id")
    if (merged["sample_barcode"].str[:PATIENT_ID_LENGTH] != merged["patient_id"]).any():
        raise ValueError("Barcode de muestra incoherente con patient_id en el mapeo WSI")
    cohort = set(cohort_patients)
    excluded_ids = set(excluded["patient_id"]) if excluded is not None and len(excluded) else set()
    keep = merged["patient_id"].isin(cohort - excluded_ids)
    frame = merged[keep].sort_values(["patient_id", "id"]).reset_index(drop=True)
    missing = sorted((cohort - excluded_ids) - set(frame["patient_id"]))
    if missing:
        raise ValueError(f"{len(missing)} pacientes de la cohorte sin WSI en el manifiesto (ej.: {missing[:3]}). "
                         "Vuelve a ejecutar scripts/00_download_and_filter_tcga.py.")
    if frame.empty:
        raise ValueError("El manifiesto WSI de la cohorte está vacío")
    seen = set(merged["patient_id"])
    report = CohortReport(
        files_in=len(merged), patients_in=len(seen), files_out=len(frame), patients_out=frame["patient_id"].nunique(),
        bytes_out=int(frame["size"].sum()), outside_cohort=sorted(seen - cohort),
        excluded_applied=sorted(excluded_ids & seen & cohort), excluded_unknown=sorted(excluded_ids - cohort))
    logger.info("Cohorte WSI: %d láminas / %d pacientes -> %d láminas / %d pacientes (%.1f GB) | fuera de la cohorte: "
                "%d pacientes | excluidos por el EDA: %d", report.files_in, report.patients_in, report.files_out,
                report.patients_out, report.bytes_out / 1e9, len(report.outside_cohort), len(report.excluded_applied))
    if report.excluded_unknown:
        logger.warning("%d pacientes excluidos no pertenecen a la cohorte válida (ignorados): %s",
                       len(report.excluded_unknown), report.excluded_unknown[:5])
    return frame, report
