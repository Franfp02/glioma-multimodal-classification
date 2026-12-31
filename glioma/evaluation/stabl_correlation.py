"""Estadísticos de correlación gen x gen para recomendar el tipo de variables artificiales de Stabl (Knockoffs o Permutaciones).

La matriz de Pearson (G x G, ~10^4 genes) no se materializa: se recorre por bloques de genes y solo se acumulan
estadísticos (pares con ``|R| > umbral``, histograma de ``|R|`` para media/mediana, genes con algún compañero
correlacionado). Con genes estandarizados (``ddof=0``) la correlación es ``R = Z^T Z / n``.

Criterio del proyecto (``pair_fraction``, config ``noise_injection_decision.decision_rule``): si al menos el 1 % de las parejas
de genes (``min_pair_fraction``) tiene ``|R| > 0.5`` (``pearson_threshold``) se recomienda ``knockoff``, porque existe una estructura de
coexpresión no despreciable cuya matriz de covarianza conviene preservar. En caso contrario se sugieren permutaciones. Otros
criterios disponibles: ``mean_abs_r`` (``|R|`` medio global frente al umbral), ``partner_fraction`` (genes con algún compañero
``|R| > umbral``) y ``report_only``.

La recomendación es **informativa** (se imprime en el log). El envoltorio de Stabl lee el tipo de variables artificiales de
``stabl.common_params.artificial_type`` en ``config_rnaseq.yaml``, que esta recomendación no modifica.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from joblib import Parallel, delayed

logger = logging.getLogger(__name__)
_BINS = 1000
RULES = ("partner_fraction", "pair_fraction", "mean_abs_r", "report_only")


def _block_stats(z: np.ndarray, start: int, stop: int, threshold: float) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Estadísticos de los pares ``(i, j)`` con ``i`` en ``[start, stop)`` y ``j > i`` (triángulo superior)."""
    n, g = z.shape
    corr = np.abs(z[:, start:stop].T @ z[:, start:g]) / n
    rows = np.arange(stop - start)[:, None]
    cols = np.arange(g - start)[None, :]
    corr[cols <= rows] = np.nan                                  # excluye diagonal y triángulo inferior
    upper = ~np.isnan(corr)
    above = (corr > threshold) & upper
    clipped = np.clip(corr[upper], 0.0, 1.0)
    hist = np.bincount(np.minimum((clipped * _BINS).astype(np.int64), _BINS - 1), minlength=_BINS)
    row_partner = above.any(axis=1)
    col_partner = np.zeros(g, dtype=bool)
    col_partner[start:] = above.any(axis=0)
    col_partner[start:stop] |= row_partner
    return int(above.sum()), hist, col_partner, upper.sum()


def pearson_pair_stats(z: np.ndarray, threshold: float = 0.5, block_size: int = 2048, n_jobs: int = 8) -> dict[str, Any]:
    """Resumen de la distribución de ``|R|`` entre todos los pares de genes.

    Args:
        z: Matriz muestras x genes ya estandarizada (``ddof=0``).
        threshold: Umbral ``|R|`` (``noise_injection_decision.pearson_threshold``).
        block_size: Genes por bloque (controla la memoria: ``block_size x G`` en float32 por hilo).
        n_jobs: Hilos.

    Returns:
        ``n_genes``, ``n_pairs``, ``n_pairs_above`` (pares con ``|R| > umbral``), ``fraction_above``, ``mean_abs_r``, ``median_abs_r`` (resolución
        1/1000), ``fraction_genes_with_partner`` y el umbral usado.
    """
    z32 = np.ascontiguousarray(z, dtype=np.float32)
    g = z32.shape[1]
    starts = list(range(0, g, block_size))
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_block_stats)(z32, s, min(s + block_size, g), threshold) for s in starts)
    n_above = sum(r[0] for r in results)
    hist = np.sum([r[1] for r in results], axis=0)
    partner = np.any([r[2] for r in results], axis=0)
    n_pairs = int(hist.sum())
    centers = (np.arange(_BINS) + 0.5) / _BINS
    cdf = np.cumsum(hist) / max(n_pairs, 1)
    stats = {"n_genes": int(g), "n_pairs": n_pairs, "n_pairs_above": int(n_above),
             "fraction_above": n_above / max(n_pairs, 1), "mean_abs_r": float((hist * centers).sum() / max(n_pairs, 1)),
             "median_abs_r": float(centers[np.searchsorted(cdf, 0.5)]),
             "fraction_genes_with_partner": float(partner.mean()), "threshold": float(threshold)}
    logger.info("Correlación de Pearson: %s", stats)
    return stats


def recommend_noise(stats: dict[str, Any], rule: str = "pair_fraction", min_pair_fraction: float = 0.01,
                    min_partner_fraction: float = 0.5) -> tuple[str, str]:
    """Recomendación del tipo de variables artificiales de Stabl según la regla configurada.

    Con la regla por defecto (``pair_fraction``) se recomienda ``knockoff`` si la fracción de parejas de genes con ``|R| > umbral``
    es al menos ``min_pair_fraction`` y ``permutation`` en caso contrario.

    Returns:
        (``"knockoff"``, ``"permutation"`` o ``"none"``; motivo en texto).
    """
    if rule not in RULES:
        raise ValueError(f"decision_rule '{rule}' desconocida; usa una de {RULES}")
    thr = stats["threshold"]
    if rule == "report_only":
        return "none", "decision_rule=report_only: solo se informan los estadísticos"
    if rule == "partner_fraction":
        value, limit = stats["fraction_genes_with_partner"], min_partner_fraction
        label, shown = f"fracción de genes con algún compañero |R| > {thr} >= {min_partner_fraction:.0%}", f"{value:.2%}"
    elif rule == "mean_abs_r":
        value, limit, label, shown = stats["mean_abs_r"], thr, f"|R| medio global >= {thr}", f"{stats['mean_abs_r']:.4f}"
    else:
        value, limit = stats["fraction_above"], min_pair_fraction
        label, shown = f"fracción de parejas de genes con |R| > {thr} >= {min_pair_fraction:.1%}", f"{value:.2%}"
    choice = "knockoff" if value >= limit else "permutation"
    verdict = ("se cumple: coexpresión no despreciable, se recomienda knockoff para preservar la covarianza" if choice == "knockoff"
               else "no se cumple: se sugieren permutaciones")
    return choice, f"{label}: observado {shown}, {verdict}"
