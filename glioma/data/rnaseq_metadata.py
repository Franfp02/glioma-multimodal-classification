"""Tabla de metadatos transcriptómicos (``metadatos_transcriptomica.csv``) de la muestra seleccionada por paciente.

Fuentes de cada variable (nada se inventa; lo que no se puede resolver queda NaN y se avisa en el log):

    * Identificadores, tipo de muestra, tamaño y ``md5``: manifiesto 1-muestra + mapeo (barcode de muestra).
    * ``split`` / ``is_test`` y las variables de ``quality_control_eda.pvca.random_effects`` presentes en
      ``patient_splits.csv`` (``Clase_Molecular``, ``cohort_project``, ``TSS`` <- ``tss_code`` mediante
      ``download.metadata.variable_aliases``).
    * ``Centro_Secuenciacion``, ``plate``, ``portion`` y ``analyte``: se derivan del barcode de la ALÍCUOTA
      (``TCGA-02-0003-01A-01R-1849-01``: portion+analyte ``01R``, plate ``1849``, centro ``01``), que se lee
      en local de la columna ``aliquot_barcode`` de ``rnaseq_file_map.csv`` (la escribe el parser de la
      script 00). Este módulo no consulta a GDC. El centro se conserva como código TCGA de 2 dígitos.

Los códigos (``tss_code``, centro, ``vial``...) son TEXTO: léelos con ``dtype=str`` para no perder ceros iniciales.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CENTER_VARIABLE: str = "Centro_Secuenciacion"
IDENTIFIER_COLUMNS: list[str] = ["patient_id", "file_id", "filename", "sample_barcode", "aliquot_barcode",
                                 "sample_type_code", "vial"]
PARTITION_COLUMNS: list[str] = ["split", "is_test"]
TECHNICAL_COLUMNS: list[str] = ["portion", "analyte", "plate", "file_size", "md5", "state", "n_candidates",
                                "selection_rule"]


def required_variables(random_effects: Iterable[str]) -> list[str]:
    """Variables simples de ``pvca.random_effects`` (descompone interacciones ``A:B``), sin duplicados y en orden."""
    names = [part.strip() for term in random_effects for part in str(term).split(":")]
    return list(dict.fromkeys(name for name in names if name))


def parse_aliquot_barcode(barcode: Optional[str]) -> dict[str, Any]:
    """Descompone un barcode de alícuota TCGA en ``portion``, ``analyte``, ``plate`` y ``Centro_Secuenciacion``.

    Devuelve NaN en los cuatro campos si el barcode falta o no tiene los 7 campos esperados.
    """
    parts = str(barcode).split("-") if isinstance(barcode, str) else []
    if len(parts) != 7 or len(parts[4]) < 3:
        return {"portion": np.nan, "analyte": np.nan, "plate": np.nan, CENTER_VARIABLE: np.nan}
    return {"portion": parts[4][:2], "analyte": parts[4][2:], "plate": parts[5], CENTER_VARIABLE: parts[6]}


def _add_aliquot_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Deriva portion/analyte/plate/centro de ``aliquot_barcode`` (ya presente) y valida su pertenencia a la muestra."""
    if "aliquot_barcode" not in table.columns:
        raise ValueError("La selección no contiene 'aliquot_barcode' (regenera rnaseq_file_map.csv con el script 00)")
    table["aliquot_barcode"] = table["aliquot_barcode"].replace("", np.nan)
    known = table["aliquot_barcode"].notna()
    belongs = pd.Series([str(a).startswith(s) for a, s in zip(table["aliquot_barcode"], table["sample_barcode"])],
                        index=table.index, dtype=bool)
    wrong = known & ~belongs
    if wrong.any():
        raise ValueError(f"{int(wrong.sum())} barcodes de alícuota no pertenecen a su muestra (ej.: "
                         f"{table.loc[wrong, ['sample_barcode', 'aliquot_barcode']].iloc[0].tolist()})")
    derived = pd.DataFrame([parse_aliquot_barcode(b) for b in table["aliquot_barcode"]], index=table.index)
    return pd.concat([table, derived], axis=1)


def _resolve_variable(table: pd.DataFrame, splits: pd.DataFrame, name: str, aliases: Mapping[str, str]) -> str:
    """Rellena la columna ``name`` desde ``patient_splits`` (con alias) y devuelve su fuente."""
    if name in table.columns:
        return "alícuota (file_map)" if name == CENTER_VARIABLE else "derivada"
    source = aliases.get(name, name)
    if source in splits.columns:
        table[name] = table["patient_id"].map(splits.set_index("patient_id")[source])
        return f"patient_splits.csv[{source}]"
    table[name] = np.nan
    return "SIN FUENTE"


def build_transcriptomic_metadata(selected: pd.DataFrame, splits: pd.DataFrame, random_effects: Iterable[str],
                                  aliases: Optional[Mapping[str, str]] = None) -> pd.DataFrame:
    """Une la selección 1-muestra/paciente con partición, variables PVCA y variables técnicas.

    Args:
        selected: Salida de :func:`glioma.data.rnaseq_selection.select_one_sample_per_patient` (incluye
            ``aliquot_barcode``, leído del mapeo local).
        splits: ``patient_splits.csv`` (``patient_id``, ``split``, ``is_test`` y variables clínicas).
        random_effects: ``quality_control_eda.pvca.random_effects`` (se descomponen las interacciones).
        aliases: correspondencia entre el nombre en PVCA y la columna de ``splits`` (``download.metadata.variable_aliases``).

    Returns:
        Una fila por paciente (orden por ``patient_id``). Las variables PVCA sin fuente salen como NaN y
        se registran con nivel WARNING; nunca se imputan.

    Raises:
        ValueError: Si hay pacientes sin partición o ``splits`` repite pacientes.
    """
    if splits["patient_id"].duplicated().any():
        raise ValueError("patient_splits.csv repite patient_id")
    needed = required_variables(random_effects)
    table = selected.rename(columns={"id": "file_id", "size": "file_size"}).copy()
    table["vial"] = table["sample_barcode"].str[15:16]
    table = _add_aliquot_columns(table)
    table = table.merge(splits[["patient_id", "split", "is_test"]], on="patient_id", how="left", validate="many_to_one")
    if table["split"].isna().any():
        raise ValueError("Pacientes seleccionados sin partición en patient_splits.csv")
    table["is_test"] = table["is_test"].astype(bool)
    sources = {name: _resolve_variable(table, splits, name, aliases or {}) for name in needed}
    for name, source in sources.items():
        level = logging.WARNING if source == "SIN FUENTE" or table[name].isna().any() else logging.INFO
        logger.log(level, "Variable PVCA %-22s fuente: %-30s | %d/%d con valor", name, source,
                   int(table[name].notna().sum()), len(table))
    interactions = [t for t in random_effects if ":" in str(t)]
    logger.info("Interacciones PVCA (se construyen en el EDA, no son columnas): %s", interactions)
    order = list(dict.fromkeys([*IDENTIFIER_COLUMNS, *PARTITION_COLUMNS, *needed, *TECHNICAL_COLUMNS]))
    return table[order].sort_values("patient_id").reset_index(drop=True)
