"""Acceso a la partición principal congelada y a la cohorte de desarrollo interno.

La tabla ``patient_splits.csv`` es la única fuente de verdad de la asignación de cada paciente a la cohorte de desarrollo
(``split == 'train'``) o al conjunto de prueba independiente (``split == 'test'``). Los torneos y los ajustes definitivos parten siempre de la
selección de desarrollo que se define aquí, de modo que ningún módulo repite la lectura ni el filtrado de la tabla.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

DEVELOPMENT_SPLIT: str = "train"


def read_patient_splits(paths: Mapping[str, Path]) -> pd.DataFrame:
    """Lee ``patient_splits.csv`` con todas las columnas como texto y sin interpretar cadenas vacías como ausentes.

    Args:
        paths: Rutas absolutas de ``config_global.paths`` (se utiliza ``processed_splits``).

    Returns:
        Tabla con una fila por paciente de la cohorte multimodal final.
    """
    return pd.read_csv(paths["processed_splits"], dtype=str, keep_default_na=False)


def development_patients(paths: Mapping[str, Path], target: str) -> pd.DataFrame:
    """Pacientes de la cohorte de desarrollo interno con su clase molecular.

    Args:
        paths: Rutas absolutas de ``config_global.paths``.
        target: Nombre de la variable objetivo (``Clase_Molecular``).

    Returns:
        Tabla con las columnas ``patient_id`` y ``target`` restringida a ``split == 'train'``.
    """
    splits = read_patient_splits(paths)
    return splits.loc[splits["split"] == DEVELOPMENT_SPLIT, ["patient_id", target]].reset_index(drop=True)
