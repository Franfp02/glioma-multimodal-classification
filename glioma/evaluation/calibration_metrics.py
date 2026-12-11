"""Métricas de discriminación y calibración de la fusión tardía (AUROC, AUPRC, MCC, *Balanced Accuracy*, Brier y ECE).

Las cuatro primeras proceden de :func:`glioma.evaluation.classification_metrics.macro_ovr_metrics` (Macro OvR). El *Brier score*
multiclase es la media sobre pacientes de la suma de cuadrados de las diferencias entre la probabilidad y la etiqueta *one-hot*
(0 es perfecto y 2 el peor valor), y el ECE (*Expected Calibration Error*) es la discrepancia media entre la confianza de la clase
predicha y su acierto, ponderada por el tamaño de cada intervalo de confianza de igual anchura (Guo et al., 2017).
"""

from __future__ import annotations

import numpy as np

from glioma.evaluation.classification_metrics import macro_ovr_metrics

FUSION_METRICS: tuple[str, ...] = ("auroc", "auprc", "mcc", "balanced_accuracy", "brier", "ece")
LOWER_IS_BETTER: tuple[str, ...] = ("brier", "ece")


def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """*Brier score* multiclase medio, ``mean_i sum_c (p_ic - 1[y_i = c])^2``."""
    proba = np.asarray(proba, dtype=np.float64)
    onehot = np.eye(proba.shape[1])[np.asarray(y_true, dtype=int)]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def expected_calibration_error(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """ECE de la clase predicha con ``n_bins`` intervalos de confianza de igual anchura en (0, 1].

    Args:
        y_true: Etiquetas enteras.
        proba: Probabilidades (n x K).
        n_bins: Número de intervalos (``evaluation.ece_bins`` de ``config_multimodal.yaml``).
    """
    proba = np.asarray(proba, dtype=np.float64)
    confidence, pred = proba.max(axis=1), proba.argmax(axis=1)
    correct = (pred == np.asarray(y_true, dtype=int)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def fusion_metrics(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Las seis métricas de :data:`FUSION_METRICS` de un conjunto de predicciones."""
    macro = macro_ovr_metrics(y_true, proba)
    return {"auroc": macro["auroc"], "auprc": macro["auprc"], "mcc": macro["mcc"], "balanced_accuracy": macro["balanced_accuracy"],
            "brier": brier_score(y_true, proba), "ece": expected_calibration_error(y_true, proba, n_bins)}
