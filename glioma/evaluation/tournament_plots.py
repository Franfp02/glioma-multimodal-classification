"""Figuras del torneo RNA-Seq: boxplots de las variantes de Stabl y paneles ROC/PR 3x2 de las 20 particiones.

Backend no interactivo (``Agg``), paleta apta para daltonismo y exportación en PNG (300 dpi) y PDF vectorial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from glioma.evaluation.classification_metrics import curve_summary  # noqa: E402
from glioma.evaluation.figure_io import save_figure  # noqa: E402

STABL_LABELS = {"lasso": "Stabl-Lasso", "adaptive_lasso": "Stabl-AL"}
METRIC_LABELS = {"sparsity": "Sparsity |S| (nº de genes)", "stability_jaccard": "Estabilidad (Jaccard medio)",
                 "auroc_baseline": "AUROC baseline (Reg. Logística)"}


def stabl_boxplots(tables: Mapping[str, pd.DataFrame], base: Path) -> list[Path]:
    """Boxplots (con puntos por partición) de las 2 variantes de Stabl en sparsity, estabilidad y AUROC baseline."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    colors = sns.color_palette("colorblind", 3)
    fig, axes = plt.subplots(1, len(tables), figsize=(5.0 * len(tables), 4.6))
    for ax, (metric, table) in zip(np.atleast_1d(axes), tables.items()):
        long = table.melt(var_name="variant", value_name="value")
        long["variant"] = long["variant"].map(lambda v: STABL_LABELS.get(v, v))
        order = [STABL_LABELS.get(v, v) for v in table.columns]
        sns.boxplot(data=long, x="variant", y="value", order=order, hue="variant", hue_order=order, palette=colors, legend=False,
                    width=0.55, fliersize=0, ax=ax)
        sns.stripplot(data=long, x="variant", y="value", order=order, color="black", size=3, alpha=0.55, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.set_title(METRIC_LABELS.get(metric, metric).split(" (")[0])
    fig.suptitle("Fase 1: variantes de Stabl en las 20 particiones", y=1.02)
    fig.tight_layout()
    return save_figure(fig, base)


def roc_pr_panel(curves: Mapping[str, Mapping[str, Sequence[np.ndarray]]], summary: pd.DataFrame, grid_roc: np.ndarray,
                 grid_pr: np.ndarray, display: Mapping[str, str], title: str, base: Path) -> list[Path]:
    """Panel (n_modelos x 2): ROC y PR Macro OvR de las 20 particiones (transparentes) con media ± sd.

    Args:
        curves: ``{clasificador: {"roc": [TPR por partición], "pr": [precisión por partición]}}`` (filas del panel en ese orden).
        summary: Tabla con ``classifier``, ``auroc`` y ``auprc`` por partición (para las leyendas).
        grid_roc: Malla de FPR; grid_pr: malla de recall.
        display: Nombre legible de cada clasificador.
        title: Título de la figura.
        base: Ruta sin extensión.
    """
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    color = sns.color_palette("colorblind")[0]
    fig, axes = plt.subplots(len(curves), 2, figsize=(10.5, 4.0 * len(curves)), squeeze=False)
    for row, (clf, kinds) in enumerate(curves.items()):
        for col, (kind, grid, metric) in enumerate((("roc", grid_roc, "auroc"), ("pr", grid_pr, "auprc"))):
            ax = axes[row, col]
            for curve in kinds[kind]:
                ax.plot(grid, curve, color=color, alpha=0.18, lw=0.9)
            mean, sd = curve_summary(kinds[kind])
            values = summary.loc[summary["classifier"] == clf, metric]
            label = f"{metric.upper()} = {values.mean():.3f} ± {values.std(ddof=1):.3f}"
            ax.fill_between(grid, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=color, alpha=0.25, lw=0)
            ax.plot(grid, mean, color="black", lw=2.2, label=label)
            if kind == "roc":
                ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("Tasa de falsos positivos" if kind == "roc" else "Recall")
            ax.set_ylabel("Sensibilidad (TPR)" if kind == "roc" else "Precisión")
            ax.set_title(f"{display.get(clf, clf)} | {'ROC' if kind == 'roc' else 'Precisión-Recall'} (Macro OvR)")
            ax.legend(loc="lower right" if kind == "roc" else "lower left", frameon=True)
    fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return save_figure(fig, base)
