"""Inferencia estadística del conjunto de prueba independiente: *bootstrap* estratificado por paciente, intervalos percentil y contrastes pareados.

* **Remuestreo estratificado:** cada muestra *bootstrap* extrae, con reposición (pudiendo repetir un mismo paciente) y DENTRO de cada clase, tantos pacientes como tiene esa clase
  en el test, de modo que las proporciones de clase son exactamente las de la muestra original y ningún remuestreo pierde una clase
  (el AUROC macro-OvR queda siempre definido). La unidad de remuestreo es el paciente (una fila por paciente).
* **Pareado:** la MISMA matriz de índices ``[B, N]`` se aplica a todos los modelos, de modo que las diferencias
  :math:`\\Delta^{(b)} = m_A^{(b)} - m_B^{(b)}` comparan los modelos sobre muestras idénticas.
* **Intervalos:** percentiles empíricos 2.5 y 97.5 de la distribución *bootstrap* (método percentil); la estimación puntual se calcula
  sobre la muestra original.
* **Contraste pareado sobre el AUROC:** :math:`p = 2\\min(\\Pr[\\Delta \\le 0], \\Pr[\\Delta \\ge 0])` (bilateral), acotado a
  :math:`[1/B, 1]` (con ``B`` remuestreos no se puede estimar un p-valor inferior a ``1/B``), y corrección de Benjamini-Hochberg dentro de
  cada bloque de comparaciones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from joblib import Parallel, delayed

from glioma.evaluation.classification_metrics import METRIC_NAMES, macro_pr_curve, macro_roc_curve, macro_ovr_metrics


@dataclass
class BootstrapResult:
    """Distribución *bootstrap* de un modelo.

    Attributes:
        metrics: ``[B, 8]`` métricas macro-OvR por remuestreo, en el orden de :data:`METRIC_NAMES`.
        roc: ``[B, G]`` TPR media (macro-OvR) por remuestreo sobre la malla de FPR.
        pr: ``[B, G]`` precisión media (macro-OvR) por remuestreo sobre la malla de recall.
    """

    metrics: np.ndarray
    roc: np.ndarray
    pr: np.ndarray


def stratified_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Índices ``[n_boot, N]`` de remuestreos estratificados por clase (proporciones idénticas a las de ``y`` en cada uno).

    Args:
        y: Etiquetas enteras de los ``N`` pacientes.
        n_boot: Número de remuestreos ``B``.
        seed: Semilla del generador (``numpy.random.default_rng``).

    Raises:
        ValueError: Si ``n_boot < 1`` o ``y`` no es unidimensional.
    """
    y = np.asarray(y)
    if y.ndim != 1 or n_boot < 1:
        raise ValueError("y debe ser unidimensional y n_boot >= 1")
    rng = np.random.default_rng(seed)
    blocks = []
    for cls in np.unique(y):
        members = np.flatnonzero(y == cls)
        blocks.append(members[rng.integers(0, len(members), size=(n_boot, len(members)))])
    return np.concatenate(blocks, axis=1)


def _one_model(y: np.ndarray, proba: np.ndarray, indices: np.ndarray, fpr_grid: np.ndarray, recall_grid: np.ndarray) -> BootstrapResult:
    """Métricas y curvas macro-OvR de un modelo en cada remuestreo."""
    metrics = np.empty((len(indices), len(METRIC_NAMES)))
    roc, pr = np.empty((len(indices), len(fpr_grid))), np.empty((len(indices), len(recall_grid)))
    for b, idx in enumerate(indices):
        yb, pb = y[idx], proba[idx]
        row = macro_ovr_metrics(yb, pb)
        metrics[b] = [row[name] for name in METRIC_NAMES]
        roc[b], pr[b] = macro_roc_curve(yb, pb, fpr_grid), macro_pr_curve(yb, pb, recall_grid)
    return BootstrapResult(metrics, roc, pr)


def bootstrap_models(y: np.ndarray, probas: Mapping[str, np.ndarray], indices: np.ndarray, fpr_grid: np.ndarray,
                     recall_grid: np.ndarray, n_jobs: int = 1) -> dict[str, BootstrapResult]:
    """Distribución *bootstrap* de cada modelo con los mismos ``indices`` (remuestreos pareados).

    Args:
        y: Etiquetas enteras (``N``).
        probas: ``{modelo: probabilidades [N, K]}``.
        indices: Salida de :func:`stratified_bootstrap_indices`.
        fpr_grid, recall_grid: Mallas comunes de las curvas ROC y PR.
        n_jobs: Procesos en paralelo (uno por modelo); el resultado no depende de este valor.
    """
    names = list(probas)
    results = Parallel(n_jobs=n_jobs)(delayed(_one_model)(y, np.asarray(probas[n], dtype=float), indices, fpr_grid, recall_grid)
                                      for n in names)
    return dict(zip(names, results))


def point_estimates(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Métricas macro-OvR sobre la muestra original (estimación puntual)."""
    return macro_ovr_metrics(y, np.asarray(proba, dtype=float))


def percentile_interval(samples: np.ndarray, level: float = 0.95, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Límites inferior y superior del intervalo percentil de nivel ``level`` (2.5 y 97.5 para 0.95)."""
    tail = 100.0 * (1.0 - level) / 2.0
    lo, hi = np.percentile(samples, [tail, 100.0 - tail], axis=axis)
    return lo, hi


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Devuelve los p-valores ajustados por FDR de Benjamini-Hochberg, con ``p_i <= p_adj_i <= 1`` y monotonía respecto al orden de los p.

    Raises:
        ValueError: Si algún p-valor no está en ``[0, 1]``.
    """
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return p
    if np.any((p < 0) | (p > 1) | np.isnan(p)):
        raise ValueError("Los valores p deben estar en [0, 1]")
    order = np.argsort(p, kind="mergesort")
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(np.maximum(adjusted, p[order]), 1.0)
    return out


def paired_difference_test(auroc_a: np.ndarray, auroc_b: np.ndarray, point_a: float, point_b: float,
                           level: float = 0.95) -> dict[str, float]:
    """Contraste *bootstrap* pareado de ``AUROC_A - AUROC_B`` con los mismos remuestreos.

    Returns:
        ``delta`` (diferencia sobre la muestra original), ``ci_low`` y ``ci_high`` (percentiles de ``Delta^(b)``) y ``p_value``
        bilateral empírico ``2 min(P[Delta <= 0], P[Delta >= 0])`` acotado a ``[1/B, 1]``.

    Raises:
        ValueError: Si las distribuciones no tienen la misma longitud.
    """
    auroc_a, auroc_b = np.asarray(auroc_a, dtype=float), np.asarray(auroc_b, dtype=float)
    if auroc_a.shape != auroc_b.shape or auroc_a.ndim != 1:
        raise ValueError("Las distribuciones bootstrap pareadas deben tener la misma longitud")
    diff, n_boot = auroc_a - auroc_b, len(auroc_a)
    p = 2.0 * min(float(np.mean(diff <= 0)), float(np.mean(diff >= 0)))
    lo, hi = percentile_interval(diff, level)
    return {"delta": float(point_a - point_b), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(1.0, max(p, 1.0 / n_boot)))}
