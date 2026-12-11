"""Lectura/validación del manifiesto de RNA-Seq y selección determinista de una muestra por paciente.

Criterio de desempate (estricto y reproducible, sin azar):

    a) Tipo de muestra: ``sample_type_priority`` de ``config_rnaseq.yaml`` (``01`` Tumor Primario antes
       que ``02`` Recurrente; cualquier otro código va después).
    b) A igual tipo, mayor ``size`` (tamaño del archivo de conteos como proxy de profundidad).
    c) Si persiste el empate, ``file_id`` en orden alfabético (se toma el primero).

El módulo es puramente local (pandas): no accede a la red ni a los archivos de conteos.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from glioma.data.gdc_manifest import read_gdc_file_map, read_gdc_manifest, write_gdc_manifest

logger = logging.getLogger(__name__)

FILE_MAP_COLUMNS: tuple[str, ...] = ("file_id", "patient_id", "sample_barcode", "aliquot_barcode")
ALIQUOT_BARCODE_LENGTH: int = 28  # p. ej. TCGA-02-0003-01A-01R-1849-01
PATIENT_ID_LENGTH: int = 12
SAMPLE_TYPE_SLICE: slice = slice(13, 15)  # posiciones 14-15 del barcode TCGA


def read_file_map(path: Path) -> pd.DataFrame:
    """Lee el mapeo ``file_id``-``patient_id``-``sample_barcode``-``aliquot_barcode`` (CSV) y lo valida.

    El barcode de alícuota (28 caracteres) lo escribe el parser del script 00; aquí se lee en local, sin
    consultar a GDC. Debe pertenecer a su ``sample_barcode``.

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si faltan columnas, hay ``file_id`` duplicados o alguna alícuota no mide
            28 caracteres / no pertenece a su muestra.
    """
    path = Path(path)
    try:
        frame = read_gdc_file_map(path, FILE_MAP_COLUMNS)
    except ValueError as exc:
        if "faltan columnas" not in str(exc):
            raise
        raise ValueError(f"{exc}. Vuelve a ejecutar scripts/00_download_and_filter_tcga.py "
                         "(el parser añade 'aliquot_barcode').") from exc
    aliquot, sample = frame["aliquot_barcode"], frame["sample_barcode"]
    belongs = pd.Series([a.startswith(s) and s != "" for a, s in zip(aliquot, sample)], index=frame.index, dtype=bool)
    invalid = (aliquot.str.len() != ALIQUOT_BARCODE_LENGTH) | ~belongs
    if invalid.any():
        raise ValueError(f"{path.name}: {int(invalid.sum())} alícuotas inválidas (no miden {ALIQUOT_BARCODE_LENGTH} "
                         f"caracteres o no pertenecen a su muestra; ej.: {aliquot[invalid].iloc[0]!r}). "
                         "Vuelve a ejecutar scripts/00_download_and_filter_tcga.py.")
    return frame[list(FILE_MAP_COLUMNS)]


def build_candidates(manifest: pd.DataFrame, file_map: pd.DataFrame) -> pd.DataFrame:
    """Une manifiesto y mapeo (1:1 por ``file_id``) y deriva el tipo de muestra del barcode.

    Raises:
        ValueError: Si algún archivo del manifiesto no tiene mapeo, o si el barcode no empieza por su
            ``patient_id`` (12 caracteres) o es demasiado corto para contener el tipo de muestra.
    """
    unmapped = set(manifest["id"]) - set(file_map["file_id"])
    if unmapped:
        raise ValueError(f"{len(unmapped)} archivos del manifiesto sin fila en el mapeo (ej.: {sorted(unmapped)[:3]})")
    merged = manifest.merge(file_map, left_on="id", right_on="file_id", how="left", validate="one_to_one")
    merged = merged.drop(columns="file_id")
    barcode = merged["sample_barcode"]
    if (barcode.str.len() < 15).any() or (barcode.str[:PATIENT_ID_LENGTH] != merged["patient_id"]).any():
        raise ValueError("Barcode de muestra inconsistente con patient_id (o sin tipo de muestra)")
    merged["sample_type_code"] = barcode.str[SAMPLE_TYPE_SLICE]
    return merged


def select_one_sample_per_patient(candidates: pd.DataFrame, type_priority: Iterable[str]) -> pd.DataFrame:
    """Selecciona un archivo por paciente aplicando el criterio a) tipo, b) mayor ``size``, c) ``file_id``.

    Args:
        candidates: Salida de :func:`build_candidates`.
        type_priority: Códigos de tipo de muestra por orden de preferencia (p. ej. ``["01", "02"]``).

    Returns:
        Un registro por paciente (orden por ``patient_id``), con las columnas del manifiesto más
        ``patient_id``, ``sample_barcode``, ``aliquot_barcode``, ``sample_type_code``, ``n_candidates`` y ``selection_rule``
        (``unico`` | ``tipo_muestra`` | ``tamano`` | ``file_id``: el primer criterio que separó al ganador).
    """
    priority = {code: rank for rank, code in enumerate(type_priority)}
    frame = candidates.assign(
        _rank=candidates["sample_type_code"].map(priority).fillna(len(priority)).astype(int))
    frame = frame.sort_values(["patient_id", "_rank", "size", "id"], ascending=[True, True, False, True],
                              kind="mergesort").reset_index(drop=True)
    position = frame.groupby("patient_id", sort=True).cumcount()
    winners = frame[position == 0].set_index("patient_id")
    runners = frame[position == 1].set_index("patient_id")[["_rank", "size"]].reindex(winners.index)
    rule = np.select(
        [runners["_rank"].isna(), runners["_rank"] != winners["_rank"], runners["size"] != winners["size"]],
        ["unico", "tipo_muestra", "tamano"], default="file_id")
    n_candidates = frame.groupby("patient_id").size().reindex(winners.index)
    selected = winners.assign(selection_rule=rule, n_candidates=n_candidates).reset_index().drop(columns="_rank")
    logger.info("Desempate: %d pacientes | reglas: %s", len(selected),
                selected["selection_rule"].value_counts().to_dict())
    return selected


def check_cohort_coverage(selected: pd.DataFrame, cohort_ids: Iterable[str]) -> pd.DataFrame:
    """Alinea la selección con la cohorte de ``patient_splits.csv``.

    Raises:
        ValueError: Si algún paciente de la cohorte no tiene ningún archivo de RNA-Seq candidato
            (la cohorte multimodal exige >= 1; volver a ejecutar el script 00).

    Returns:
        La selección restringida a la cohorte (los pacientes ajenos se descartan con aviso).
    """
    cohort = set(cohort_ids)
    missing = sorted(cohort - set(selected["patient_id"]))
    if missing:
        raise ValueError(f"{len(missing)} pacientes de la cohorte sin RNA-Seq en el manifiesto (ej.: {missing[:3]}). "
                         "Vuelve a ejecutar scripts/00_download_and_filter_tcga.py.")
    extra = set(selected["patient_id"]) - cohort
    if extra:
        logger.warning("%d pacientes del manifiesto no pertenecen a la cohorte final y se descartan", len(extra))
    return selected[selected["patient_id"].isin(cohort)].reset_index(drop=True)


def write_manifest_1sample(selected: pd.DataFrame, columns: Sequence[str], path: Path) -> Path:
    """Escribe el manifiesto GDC filtrado (TSV de 5 columnas, un archivo por paciente) y lo re-valida."""
    if not selected["patient_id"].is_unique:
        raise ValueError("La selección contiene pacientes repetidos")
    path = write_gdc_manifest(selected, columns, path)
    check = read_gdc_manifest(path, columns)
    logger.info("%s: %d archivos (1 por paciente) | %.2f GB", path.name, len(check), check["size"].sum() / 1e9)
    return path
