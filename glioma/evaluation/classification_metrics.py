"""Métricas multiclase Macro One-vs-Rest y curvas ROC/PR promediadas por clase (sobre una malla común).

Principales (``rnaseq_tournament.primary_metrics``) ``auroc``, ``auprc``, ``mcc`` y ``f1_macro``; secundarias (material
suplementario) ``balanced_accuracy``, ``accuracy``, ``precision_macro`` y ``recall_macro``. Las métricas de clase dura usan
el ``argmax`` de las probabilidades.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

METRIC_NAMES: tuple[str, ...] = ("auroc", "auprc", "mcc", "f1_macro", "balanced_accuracy", "accuracy", "precision_macro",
                                 "recall_macro")


def _normalize(proba: np.ndarray) -> np.ndarray:
    """Normaliza las filas para que sumen 1 (``roc_auc_score`` multiclase lo exige)."""
    proba = np.asarray(proba, dtype=float)
    return proba / proba.sum(axis=1, keepdims=True)


def macro_ovr_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Las ocho métricas Macro OvR de un conjunto de predicciones.

    Args:
        y_true: Etiquetas enteras 0..K-1.
        proba: Probabilidades (n x K) en el orden de las clases.

    Returns:
        Diccionario ``{métrica: valor}`` con las claves de :data:`METRIC_NAMES`.
    """
    proba = _normalize(proba)
    n_classes = proba.shape[1]
    labels = list(range(n_classes))
    pred = proba.argmax(axis=1)
    return {
        "auroc": float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels)),
        "auprc": float(np.mean([average_precision_score((y_true == k).astype(int), proba[:, k]) for k in labels])),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", labels=labels, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_macro": float(precision_score(y_true, pred, average="macro", labels=labels, zero_division=0)),
        "recall_macro": float(recall_score(y_true, pred, average="macro", labels=labels, zero_division=0)),
    }


def macro_roc_curve(y_true: np.ndarray, proba: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """TPR media de las curvas ROC One-vs-Rest de cada clase interpolada en ``grid`` (FPR)."""
    proba = _normalize(proba)
    curves = []
    for k in range(proba.shape[1]):
        fpr, tpr, _ = roc_curve((y_true == k).astype(int), proba[:, k])
        curves.append(np.interp(grid, fpr, tpr))
    return np.mean(curves, axis=0)


def macro_pr_curve(y_true: np.ndarray, proba: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Precisión media de las curvas PR One-vs-Rest de cada clase en ``grid`` (recall).

    Cada curva usa la precisión interpolada (envolvente monótona, como en PASCAL VOC): para un recall ``r`` es la máxima
    precisión alcanzada con recall ``>= r``. Evita el artefacto de ``np.interp`` con recalls repetidos.
    """
    proba = _normalize(proba)
    curves = []
    for k in range(proba.shape[1]):
        precision, recall, _ = precision_recall_curve((y_true == k).astype(int), proba[:, k])
        recall, precision = recall[::-1], precision[::-1]                       # recall ascendente
        envelope = np.maximum.accumulate(precision[::-1])[::-1]                 # máximo de precisión con recall >= r
        idx = np.minimum(np.searchsorted(recall, grid, side="left"), len(recall) - 1)
        curves.append(envelope[idx])
    return np.mean(curves, axis=0)


def curve_summary(curves: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Media y desviación típica (``ddof=1``) punto a punto de las curvas de las particiones."""
    stack = np.vstack(curves)
    return stack.mean(axis=0), stack.std(axis=0, ddof=1) if len(stack) > 1 else np.zeros(stack.shape[1])


def metrics_frame(rows: Sequence[dict]) -> pd.DataFrame:
    """Tabla larga de métricas por partición y modelo (columnas de identificación + :data:`METRIC_NAMES`)."""
    return pd.DataFrame(list(rows))
