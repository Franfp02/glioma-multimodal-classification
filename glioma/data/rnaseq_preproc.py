"""Preprocesamiento adaptativo de conteos para modelado: ``filterByExpr``, TMM, ``log2(CPM_TMM + prior)`` y Z-score.

Todas las funciones reciben **únicamente** datos de entrenamiento: el ajuste (genes retenidos, factores TMM, media y
desviación por gen) nunca ve el conjunto de test. Los parámetros salen de ``preprocessing`` en ``config_rnaseq.yaml``.

El ajuste de TMM queda congelado en :class:`TmmState` (genes retenidos, muestra de referencia con sus conteos y escala
geométrica de entrenamiento); :func:`project_log2_cpm` y :func:`apply_zscore` lo aplican a validación/test sin que
ninguna muestra nueva influya en la normalización ni dependa de las demás muestras del lote.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from glioma.utils.r_bridge import r_filter_by_expr_tmm, r_project_tmm

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TmmState:
    """Estado de ``filterByExpr`` + TMM ajustado en entrenamiento, necesario para proyectar sobre val/test.

    Attributes:
        gene_ids: Genes de entrada, en el orden exacto del ajuste (la proyección exige el mismo orden).
        keep: Máscara booleana ``filterByExpr`` sobre ``gene_ids``.
        ref_index: Columna de la muestra de referencia TMM dentro de la matriz de entrenamiento (0-based).
        ref_sample: Identificador de esa muestra (trazabilidad).
        ref_counts: Conteos crudos (todos los genes) de la muestra de referencia.
        log_gm_raw: Log de la media geométrica de los factores crudos de entrenamiento (escala congelada).
        prior_count: ``log_cpm_prior_count`` usado en ``log2(CPM + prior)``.
    """

    gene_ids: pd.Index
    keep: np.ndarray
    ref_index: int
    ref_sample: str
    ref_counts: np.ndarray
    log_gm_raw: float
    prior_count: float

    @property
    def kept_gene_ids(self) -> pd.Index:
        """Genes que superan ``filterByExpr`` en entrenamiento."""
        return self.gene_ids[self.keep]


@dataclass
class LogCpmResult:
    """Expresión log2(CPM_TMM + prior) de los genes retenidos (muestras x genes), su trazabilidad y el estado TMM congelado."""

    log_cpm: pd.DataFrame
    norm_factors: pd.Series
    n_genes_input: int
    tmm_state: TmmState

    @property
    def n_genes_kept(self) -> int:
        """Genes que superan ``filterByExpr``."""
        return self.log_cpm.shape[1]


def _log_cpm(kept_counts: np.ndarray, lib_size: np.ndarray, norm_factors: np.ndarray, prior_count: float) -> np.ndarray:
    """``log2(CPM_TMM + prior)`` para conteos genes x muestras; devuelve muestras x genes."""
    cpm = kept_counts / (lib_size * norm_factors)[None, :] * 1e6
    return np.log2(cpm + float(prior_count)).T


def log2_cpm_tmm(counts: pd.DataFrame, groups: Sequence[str], filter_cfg: dict[str, Any], tmm_cfg: dict[str, Any]) -> LogCpmResult:
    """``filterByExpr`` (diseño por grupo) + TMM + ``log2(CPM_TMM + prior_count)``.

    Args:
        counts: Conteos crudos genes x muestras (solo entrenamiento).
        groups: ``Clase_Molecular`` por muestra, en el orden de las columnas de ``counts``.
        filter_cfg: ``preprocessing.edger_filter_by_expr`` (``enabled``, ``min_count``, ``min_total_count``, ``large_n``).
        tmm_cfg: ``preprocessing.tmm_normalization`` (``log_cpm_prior_count``).

    Returns:
        :class:`LogCpmResult`; ``log_cpm`` tiene muestras en filas y genes retenidos en columnas y ``tmm_state`` el
        estado a congelar para :func:`project_log2_cpm`.
    """
    if not filter_cfg.get("enabled", True):
        raise ValueError("preprocessing.edger_filter_by_expr.enabled=false no está soportado en el modelo")
    values = counts.to_numpy(dtype=np.float64)
    res = r_filter_by_expr_tmm(values, groups, filter_cfg["min_count"], filter_cfg["min_total_count"], filter_cfg["large_n"])
    keep = res["keep"]
    prior = float(tmm_cfg["log_cpm_prior_count"])
    log_cpm = _log_cpm(values[keep], res["lib_size"], res["norm_factors"], prior)
    frame = pd.DataFrame(log_cpm, index=counts.columns, columns=counts.index[keep])
    ref = int(res["ref_index"])
    state = TmmState(gene_ids=counts.index.copy(), keep=keep.copy(), ref_index=ref, ref_sample=str(counts.columns[ref]),
                     ref_counts=values[:, ref].copy(), log_gm_raw=float(res["log_gm_raw"]), prior_count=prior)
    logger.info("filterByExpr+TMM: %d -> %d genes | factores TMM: min %.3f, max %.3f | referencia TMM: %s", values.shape[0], keep.sum(),
                res["norm_factors"].min(), res["norm_factors"].max(), state.ref_sample)
    return LogCpmResult(frame, pd.Series(res["norm_factors"], index=counts.columns, name="norm_factor"), values.shape[0], state)


def project_log2_cpm(counts: pd.DataFrame, state: TmmState) -> pd.DataFrame:
    """Proyecta conteos nuevos (val/test) con el estado TMM de entrenamiento: ``log2(CPM_TMM + prior)``.

    Usa los genes retenidos, la muestra de referencia y la escala geométrica de entrenamiento; el resultado de cada
    muestra no depende de las demás muestras de ``counts``.

    Args:
        counts: Conteos crudos genes x muestras, con exactamente los mismos genes y orden que el entrenamiento.
        state: :attr:`LogCpmResult.tmm_state` del ajuste de entrenamiento.

    Returns:
        DataFrame muestras x genes retenidos (mismas columnas que el ``log_cpm`` de entrenamiento).

    Raises:
        ValueError: Si los genes no coinciden en contenido u orden con los del ajuste.
    """
    if not counts.index.equals(state.gene_ids):
        raise ValueError("Los genes de los conteos nuevos deben coincidir (contenido y orden) con los del ajuste de entrenamiento")
    values = counts.to_numpy(dtype=np.float64)
    res = r_project_tmm(values, state.ref_counts, state.keep, state.log_gm_raw)
    return pd.DataFrame(_log_cpm(values[state.keep], res["lib_size"], res["norm_factors"], state.prior_count),
                        index=counts.columns, columns=state.kept_gene_ids)


def zscore_columns(x: np.ndarray, with_mean: bool = True, with_std: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score por gen (columna) con ``ddof=0``; los genes de varianza nula quedan con desviación 1 (z = 0).

    Returns:
        (matriz estandarizada, media por gen, desviación por gen): los parámetros de TRAIN para proyectar a val/test.
    """
    mean = x.mean(axis=0) if with_mean else np.zeros(x.shape[1])
    std = x.std(axis=0) if with_std else np.ones(x.shape[1])
    std = np.where(std > 0, std, 1.0)
    return (x - mean) / std, mean, std


def apply_zscore(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Aplica a val/test la media y desviación por gen de ENTRENAMIENTO (``zscore_columns``)."""
    return (x - mean) / std
