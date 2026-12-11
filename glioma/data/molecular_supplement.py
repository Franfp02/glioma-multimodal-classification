"""Carga de la tabla suplementaria molecular de TCGA-LGG/GBM (Ceccarelli et al., Cell 2016).

GDC ``/cases`` no contiene IDH completo, 1p/19q, MGMT, TERT, ATRX, chr7/10 ni CNA; por eso estos
marcadores proceden de la tabla suplementaria que el usuario coloca en
``tcga_download.molecular_supplement.path``. Las columnas se localizan por nombre normalizado
(minúsculas, solo alfanuméricos) según ``column_map`` de ``config_global.yaml``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PATIENT_REGEX = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}$")
REQUIRED_FIELDS: tuple[str, ...] = ("idh_status", "codeletion_1p19q")  # sin ellos no hay target

_IDH_TOKENS: dict[str, str] = {
    "wildtype": "Wildtype", "wt": "Wildtype", "idhwt": "Wildtype", "idhwildtype": "Wildtype",
    "mutant": "Mutant", "mut": "Mutant", "mutated": "Mutant", "idhmut": "Mutant", "idhmutant": "Mutant",
}
_CODEL_TOKENS: dict[str, str] = {
    "codel": "codel", "codeleted": "codel", "codeletion": "codel",
    "noncodel": "non-codel", "noncodeleted": "non-codel", "nocodel": "non-codel", "noncodeletion": "non-codel",
}
_MISSING_TOKENS = frozenset({"", "na", "nan", "none", "null", "unknown", "notavailable", "notevaluated",
                             "notreported", "notapplicable", "n/a"})


def norm_token(value: Any) -> str:
    """Normaliza un valor o nombre de columna: minúsculas y solo caracteres alfanuméricos."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def normalize_idh(value: Any) -> Optional[str]:
    """Devuelve ``'Wildtype'``, ``'Mutant'`` o ``None`` (nulo o valor no reconocido)."""
    return _IDH_TOKENS.get(norm_token(value)) if not _is_missing(value) else None


def normalize_codel(value: Any) -> Optional[str]:
    """Devuelve ``'codel'``, ``'non-codel'`` o ``None``. Coincidencia exacta tras normalizar."""
    return _CODEL_TOKENS.get(norm_token(value)) if not _is_missing(value) else None


def _is_missing(value: Any) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return True
    return norm_token(value) in _MISSING_TOKENS


def _read_table(path: Path, sheet_name: Any, header_row: int = 0) -> pd.DataFrame:
    """Lee csv / tsv / xlsx como texto (``dtype=str``: evita convertir ``2`` en ``2.0``).

    ``header_row`` (0-indexada) solo aplica a Excel: la hoja S1A de Ceccarelli lleva una fila
    encima de los encabezados reales.
    """
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=sheet_name, header=header_row, dtype=str)
    sep = "\t" if suffix in (".tsv", ".txt") else None
    return pd.read_csv(path, sep=sep, engine="python", dtype=str)


def _resolve_column(frame: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """Primera columna cuyo nombre normalizado coincide con algún candidato (orden de prioridad)."""
    by_norm = {norm_token(col): col for col in frame.columns}
    for cand in candidates:
        if norm_token(cand) in by_norm:
            return by_norm[norm_token(cand)]
    return None


def load_molecular_supplement(path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """Carga la tabla suplementaria y devuelve una fila por ``patient_id``.

    Args:
        path: Fichero csv / tsv / xlsx.
        cfg: Sección ``tcga_download.molecular_supplement`` de ``config_global.yaml``.

    Returns:
        DataFrame con ``patient_id`` y todas las columnas de ``column_map``. ``idh_status`` y
        ``codeletion_1p19q`` quedan normalizados (``Wildtype``/``Mutant``; ``codel``/``non-codel``);
        los valores ausentes o no reconocidos y las columnas inexistentes en el fichero quedan como NaN.

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si falta la columna de ID o alguna columna de ``REQUIRED_FIELDS``.
    """
    if not path.exists():
        raise FileNotFoundError(f"No existe la tabla suplementaria molecular: {path}")
    raw = _read_table(path, cfg.get("sheet_name", 0), cfg.get("header_row", 0))
    id_col = _resolve_column(raw, cfg["id_column"])
    if id_col is None:
        raise ValueError(f"{path.name}: ninguna columna de ID entre {cfg['id_column']}; hay {list(raw.columns)[:15]}. "
                         f"Revisa sheet_name ({cfg.get('sheet_name')!r}) y header_row ({cfg.get('header_row', 0)}).")
    logger.info("Suplemento %s [hoja=%r, header_row=%s]: %d filas, %d columnas", path.name, cfg.get("sheet_name"),
                cfg.get("header_row", 0), len(raw), raw.shape[1])

    out = pd.DataFrame({"patient_id": raw[id_col].astype(str).str.strip().str[:12]})
    out = out[out["patient_id"].str.match(PATIENT_REGEX)].copy()
    resolved: dict[str, Optional[str]] = {}
    for field, candidates in cfg["column_map"].items():
        resolved[field] = _resolve_column(raw, candidates)
        values = raw.loc[out.index, resolved[field]] if resolved[field] else pd.Series(np.nan, index=out.index)
        out[field] = values.where(~values.map(_is_missing), np.nan)
        out[field] = out[field].map(lambda v: v.strip() if isinstance(v, str) else v)

    absent = [f for f, col in resolved.items() if col is None]
    if set(absent) & set(REQUIRED_FIELDS):
        raise ValueError(f"{path.name}: faltan columnas imprescindibles {sorted(set(absent) & set(REQUIRED_FIELDS))}")
    if absent:
        logger.warning("Columnas no encontradas en %s (quedan NaN, no se usan para filtrar): %s", path.name, absent)

    for field, normalizer in (("idh_status", normalize_idh), ("codeletion_1p19q", normalize_codel)):
        unrecognized = out.loc[out[field].notna() & out[field].map(normalizer).isna(), field]
        if len(unrecognized):  # valor presente pero fuera del vocabulario: se avisa en vez de descartar en silencio
            logger.warning("%s: %d valores no reconocidos -> NaN. Ejemplos: %s", field, len(unrecognized),
                           sorted(unrecognized.unique())[:5])
        out[field] = out[field].map(normalizer)
    duplicated = out["patient_id"].duplicated(keep="first")
    if duplicated.any():
        logger.warning("%d filas duplicadas por patient_id en el suplemento; se conserva la primera", duplicated.sum())
    return out[~duplicated].reset_index(drop=True)
