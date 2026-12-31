"""PCA-SNR (estilo Quartet) y detección de outliers por Leave-One-Out (LOO).

Definición (grupos = ``Clase_Molecular``; ``w_k`` = proporción de varianza explicada de la PC ``k``)::

    d_ij   = sum_k w_k (s_ik - s_jk)^2                      (distancia ponderada en PC1..PC_K)
    signal = media de d_ij en pares de grupos distintos
    noise  = media de d_ij en pares del mismo grupo
    SNR    = 10 * log10(signal / noise)                      [dB]

LOO: para cada muestra ``i`` se re-estandariza (Z-score por gen), se repite la PCA sin ella y se calcula
``SNR_{-i}``. ``DeltaSNR_i = SNR_{-i} - SNR_global``: una muestra que degrada la separación de clases aparece con
``DeltaSNR_i`` alto (criterio de decisión: consenso robusto en
``glioma.evaluation.outlier_detection``; el SNR global es una métrica descriptiva, sin umbral fijo).

Implementación eficiente: la PCA se obtiene de los autovectores de la matriz de Gram ``Z Z^T`` (n x n) y las sumas de
distancias por pares se calculan en O(n) mediante ``sum_{i<j}(x_i-x_j)^2 = n*sum(x^2) - (sum x)^2``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import eigh

from glioma.data.rnaseq_preproc import zscore_columns

logger = logging.getLogger(__name__)


@dataclass
class SnrResult:
    """SNR global y por Leave-One-Out."""

    snr_db: float
    snr_loo_db: np.ndarray       # SNR_{-i}
    delta_db: np.ndarray         # SNR_{-i} - SNR_global


def pca_from_gram(z: np.ndarray, n_components: int) -> tuple[np.ndarray, np.ndarray]:
    """Scores y proporción de varianza de las ``n_components`` primeras PCs de ``z`` (columnas ya centradas).

    Returns:
        (scores ``n x k`` ordenados por varianza decreciente, proporción de varianza explicada ``k``).
    """
    gram = z @ z.T
    n = gram.shape[0]
    k = min(n_components, n)
    eigenvalues, vectors = eigh(gram, subset_by_index=[n - k, n - 1])
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = np.clip(eigenvalues[order], 0, None), vectors[:, order]
    total = np.trace(gram)
    return vectors * np.sqrt(eigenvalues), eigenvalues / total


def _pair_sums(scores: np.ndarray, weights: np.ndarray) -> float:
    """Suma de ``d_ij`` ponderadas sobre todos los pares ``i<j`` de un conjunto de puntos."""
    n = scores.shape[0]
    per_pc = n * (scores ** 2).sum(axis=0) - scores.sum(axis=0) ** 2
    return float((weights * per_pc).sum())


def snr_db(scores: np.ndarray, var_ratio: np.ndarray, labels: np.ndarray) -> float:
    """SNR en dB de unos scores de PCA dados (ver docstring del módulo); ``nan`` si no hay pares intra-grupo."""
    labels = np.asarray(labels)
    n = len(labels)
    total_sum = _pair_sums(scores, var_ratio)
    within_sum, within_pairs = 0.0, 0
    for group in np.unique(labels):
        mask = labels == group
        within_sum += _pair_sums(scores[mask], var_ratio)
        within_pairs += mask.sum() * (mask.sum() - 1) // 2
    between_pairs = n * (n - 1) // 2 - within_pairs
    if within_pairs == 0 or between_pairs == 0 or within_sum <= 0:
        return float("nan")
    signal = (total_sum - within_sum) / between_pairs
    noise = within_sum / within_pairs
    return float(10.0 * np.log10(signal / noise))


def snr_of_expression(x: np.ndarray, labels: np.ndarray, n_components: int = 2, with_mean: bool = True,
                      with_std: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Z-score + PCA + SNR de una matriz muestras x genes. Devuelve (SNR, scores, proporción de varianza)."""
    z, _, _ = zscore_columns(x, with_mean, with_std)
    scores, ratio = pca_from_gram(z, n_components)
    return snr_db(scores, ratio, labels), scores, ratio


def loo_delta_snr(x: np.ndarray, labels: np.ndarray, n_components: int = 2, n_jobs: int = 8,
                  with_mean: bool = True, with_std: bool = True) -> SnrResult:
    """SNR global y ``DeltaSNR_i = SNR_{-i} - SNR`` para cada muestra (re-estandarizando sin la muestra ``i``).

    Args:
        x: Expresión log2(CPM_TMM+prior) muestras x genes (solo entrenamiento, genes ya filtrados).
        labels: ``Clase_Molecular`` por muestra.
        n_components: PCs usadas (2 = PC1 y PC2).
        n_jobs: Hilos (BLAS libera el GIL; el resultado no depende del número de hilos).
    """
    labels = np.asarray(labels)
    n = x.shape[0]
    global_snr, _, _ = snr_of_expression(x, labels, n_components, with_mean, with_std)

    def _one(i: int) -> float:
        keep = np.arange(n) != i
        return snr_of_expression(x[keep], labels[keep], n_components, with_mean, with_std)[0]

    loo = np.array(Parallel(n_jobs=n_jobs, prefer="threads")(delayed(_one)(i) for i in range(n)))
    logger.info("SNR global %.2f dB | DeltaSNR LOO: min %.3f, max %.3f dB", global_snr, np.nanmin(loo - global_snr),
                np.nanmax(loo - global_snr))
    return SnrResult(snr_db=global_snr, snr_loo_db=loo, delta_db=loo - global_snr)
