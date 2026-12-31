"""PVCA (Principal Variance Component Analysis) con modelos lineales mixtos ajustados por REML.

Algoritmo (Li et al., 2009), con los efectos aleatorios EXACTOS de ``quality_control_eda.pvca.random_effects``:

1. PCA de la matriz muestras x genes estandarizada; se retienen las primeras ``k`` PCs hasta acumular
   ``variance_threshold`` (60-80 % de la varianza).
2. Por cada PC: ``lmer(PC ~ 1 + (1|t1) + (1|t2) + ... + (1|A:B), REML = TRUE)`` y fracciones de varianza por término
   (más el residuo).
3. Media de las fracciones ponderada por la proporción de varianza de cada PC.

Se implementa a medida (en lugar de ``pvca::pvcaBatchAssess``) porque éste añade todas las interacciones por pares,
mientras que el diseño del proyecto fija solo la interacción ``Centro_Secuenciacion:Clase_Molecular``.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from glioma.data.rnaseq_preproc import zscore_columns
from glioma.utils.r_bridge import r_lmm_variance_components

logger = logging.getLogger(__name__)
THRESHOLD_BOUNDS = (0.60, 0.80)


@dataclass
class PvcaResult:
    """Resultado de PVCA: porcentaje de varianza por factor (incluye ``Residual``; suma el 100 %)."""

    percent: pd.Series
    n_components: int
    cumulative_variance: float
    fit_status: dict[str, int]
    singular_weight: float = 0.0            # fracción de la varianza ponderada que descansa en ajustes singulares
    terms: tuple[str, ...] = ()


def n_components_for_threshold(var_ratio: np.ndarray, threshold: float) -> int:
    """Menor número de PCs cuya varianza acumulada alcanza ``threshold``."""
    return int(np.searchsorted(np.cumsum(var_ratio), threshold - 1e-12) + 1)


def run_pvca(x: np.ndarray, meta: pd.DataFrame, terms: Sequence[str], variance_threshold: float = 0.70,
             with_mean: bool = True, with_std: bool = True) -> PvcaResult:
    """PVCA de una matriz muestras x genes (log2 CPM-TMM) con los metadatos alineados por fila.

    Args:
        x: Expresión muestras x genes (solo entrenamiento).
        meta: Metadatos con una fila por muestra (mismo orden que ``x``).
        terms: Efectos aleatorios (``"A"`` o ``"A:B"`` para interacciones).
        variance_threshold: Varianza acumulada objetivo; debe estar en [0.60, 0.80].

    Returns:
        :class:`PvcaResult`.
    """
    low, high = THRESHOLD_BOUNDS
    if not low <= variance_threshold <= high:
        raise ValueError(f"pvca.variance_threshold={variance_threshold} fuera del rango permitido [{low}, {high}]")
    missing = sorted({name for term in terms for name in term.split(":")} - set(meta.columns))
    if missing:
        raise ValueError(f"Faltan columnas de metadatos para PVCA: {missing}")
    z, _, _ = zscore_columns(x, with_mean, with_std)
    gram = z @ z.T
    eigenvalues, vectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = np.clip(eigenvalues[order], 0, None), vectors[:, order]
    ratio = eigenvalues / eigenvalues.sum()
    k = n_components_for_threshold(ratio, variance_threshold)
    pcs = vectors[:, :k] * np.sqrt(eigenvalues[:k])
    variances, status = r_lmm_variance_components(pcs, meta.reset_index(drop=True), terms)
    ok = ~np.isnan(variances).any(axis=1)
    ok[ok] = variances[ok].sum(axis=1) > 0                       # PC sin varianza estimable: no aporta fracciones
    if not ok.any():
        raise RuntimeError("Ningún modelo lmer convergió: PVCA no se puede calcular")
    fractions = variances[ok] / variances[ok].sum(axis=1, keepdims=True)
    weights = ratio[:k][ok] / ratio[:k][ok].sum()
    percent = pd.Series((weights[:, None] * fractions).sum(axis=0) * 100.0, index=[*terms, "Residual"])
    cumulative = float(ratio[:k].sum())
    stats = dict(Counter(status))
    singular_weight = float((ratio[:k] / ratio[:k].sum())[np.asarray(status) == "singular"].sum())
    logger.info("PVCA %s: %d PCs (%.1f %% de varianza) | ajustes: %s (peso singular %.0f %%) | %%: %s", list(terms), k,
                cumulative * 100, stats, singular_weight * 100, {name: round(value, 2) for name, value in percent.items()})
    return PvcaResult(percent=percent, n_components=k, cumulative_variance=cumulative, fit_status=stats,
                      singular_weight=singular_weight, terms=tuple(terms))
