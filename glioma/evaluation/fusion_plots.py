"""Figuras de la validación interna de la fusión tardía calibrada (métricas por partición y estabilidad de los parámetros)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Sequence  # noqa: E402

from glioma.evaluation.calibration_metrics import FUSION_METRICS  # noqa: E402
from glioma.evaluation.figure_io import OKABE_ITO, save_figure  # noqa: E402

METRIC_LABELS: dict[str, str] = {"auroc": "AUROC Macro OvR", "auprc": "AUPRC Macro OvR", "mcc": "MCC", "balanced_accuracy": "Balanced Accuracy",
                                 "brier": "Brier score (menor es mejor)", "ece": "ECE (menor es mejor)"}
METHOD_LABELS: dict[str, str] = {"rna": "RNA-Seq (ganador)", "wsi": "WSI (ganador)", "fusion": "Fusión tardía"}
METHOD_COLORS: dict[str, str] = {"rna": OKABE_ITO["blue"], "wsi": OKABE_ITO["orange"], "fusion": OKABE_ITO["green"]}


def fold_metrics_figure(folds: pd.DataFrame, base: Path, methods: Sequence[str] = ("rna", "wsi", "fusion")) -> list[Path]:
    """Seis paneles con la distribución de cada métrica en las 20 particiones para los modelos unimodales ganadores y la fusión.

    Args:
        folds: Tabla larga con ``partition_id``, ``method`` y las columnas de :data:`FUSION_METRICS`.
        base: Ruta de destino sin extensión (PNG a 300 ppp y PDF).
        methods: Métodos a representar, en orden.

    Returns:
        Rutas escritas.
    """
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), FUSION_METRICS):
        data = [folds.loc[folds["method"] == m].sort_values("partition_id")[metric].to_numpy() for m in methods]
        box = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
        for patch, m in zip(box["boxes"], methods):
            patch.set(facecolor=METHOD_COLORS[m], alpha=0.35, edgecolor="0.3")
        for i, (values, m) in enumerate(zip(data, methods), start=1):
            ax.scatter(np.full(len(values), i) + np.linspace(-0.15, 0.15, len(values)), values, s=9, color=METHOD_COLORS[m], zorder=3)
        ax.set_xticks(range(1, len(methods) + 1), [METHOD_LABELS[m] for m in methods], rotation=15, fontsize=8)
        ax.set_title(METRIC_LABELS[metric], fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Fusión tardía calibrada frente a los modelos unimodales ganadores (20 particiones, conjunto de test de cada una)", fontsize=11)
    return save_figure(fig, base)


def parameter_stability_figure(params: pd.DataFrame, final: dict[str, float], base: Path) -> list[Path]:
    """Tres paneles con ``T_rna``, ``T_wsi`` y ``alpha`` en las 20 particiones y el valor definitivo (línea discontinua).

    Args:
        params: Tabla con ``partition_id``, ``T_rna``, ``T_wsi`` y ``alpha`` por partición.
        final: Parámetros definitivos con las mismas claves.
        base: Ruta de destino sin extensión.
    """
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), constrained_layout=True)
    for ax, (key, label) in zip(axes, (("T_rna", "$T_{\\mathrm{rna}}$"), ("T_wsi", "$T_{\\mathrm{wsi}}$"), ("alpha", "$\\alpha$"))):
        values = params.sort_values("partition_id")[key].to_numpy()
        ax.scatter(np.arange(len(values)), values, s=18, color=OKABE_ITO["blue"], label="Particiones")
        ax.axhline(final[key], color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.2, label=f"Definitivo ({final[key]:.3f})")
        ax.set_xlabel("Partición")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Estabilidad de los parámetros de la fusión en las 20 particiones", fontsize=11)
    return save_figure(fig, base)
