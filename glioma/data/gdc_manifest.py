"""Lectura, validación y escritura de manifiestos GDC y tablas ``file_id``-``patient_id`` (independiente de la modalidad).

Compartido por RNA-Seq (``rnaseq_selection``), WSI (``wsi_cohort`` / ``wsi_batches``) y ``gdc_download``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)


def read_gdc_manifest(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    """Lee un manifiesto GDC (TSV) exigiendo EXACTAMENTE las columnas oficiales y ``size`` entero.

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si las columnas no coinciden, hay ``id`` duplicados o valores nulos.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe el manifiesto: {path}")
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if list(frame.columns) != list(columns):
        raise ValueError(f"{path.name}: columnas {list(frame.columns)}; se esperaban {list(columns)}")
    if frame["id"].duplicated().any() or (frame[list(columns)] == "").any().any():
        raise ValueError(f"{path.name}: 'id' duplicado o campos vacíos")
    frame["size"] = frame["size"].astype("int64")
    return frame


def write_gdc_manifest(frame: pd.DataFrame, columns: Sequence[str], path: Path) -> Path:
    """Escribe un manifiesto GDC (TSV con las columnas oficiales, en ese orden) y lo vuelve a validar leyéndolo.

    Raises:
        ValueError: Si faltan columnas o hay ``id`` duplicados (nunca se escribe un manifiesto inválido).
    """
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Faltan columnas de manifiesto: {missing}")
    if frame["id"].duplicated().any():
        raise ValueError("El manifiesto a escribir tiene 'id' duplicados")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame[list(columns)].to_csv(path, sep="\t", index=False)
    read_gdc_manifest(path, columns)
    return path


def read_gdc_file_map(path: Path, required_columns: Sequence[str]) -> pd.DataFrame:
    """Lee un mapeo CSV (``file_id``, ``patient_id``, ...) comprobando existencia, columnas y ``file_id`` únicos.

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si faltan columnas o ``file_id`` está duplicado.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe la tabla de mapeo: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in required_columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}: faltan columnas {missing}")
    if frame["file_id"].duplicated().any():
        raise ValueError(f"{path.name}: 'file_id' duplicado")
    return frame
