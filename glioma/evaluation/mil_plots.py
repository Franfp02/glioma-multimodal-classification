"""Figuras del torneo WSI-MIL: boxplots de AUROC/AUPRC de los 4 agregadores (el panel ROC/PR 4x2 reutiliza ``roc_pr_panel``).

Backend no interactivo (``Agg``), paleta apta para daltonismo y exportación en PNG (300 dpi) y PDF vectorial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from glioma.evaluation.figure_io import save_figure  # noqa: E402

METRIC_TITLES = {"auroc": "AUROC (Macro OvR, por paciente)", "auprc": "AUPRC (Macro OvR, por paciente)"}


def aggregator_boxplots(metrics: pd.DataFrame, order: Sequence[str], display: Mapping[str, str], n_partitions: int, base: Path,
                        names: Sequence[str] = ("auroc", "auprc")) -> list[Path]:
    """Boxplots (con un punto por partición) de las métricas ``names`` para cada agregador.

    Args:
        metrics: Tabla larga con ``aggregator`` y las columnas de ``names`` (una fila por partición y agregador).
        order: Orden de los agregadores en el eje x.
        display: Nombre legible de cada agregador.
        n_partitions: Número de particiones (título).
        base: Ruta sin extensión.
        names: Métricas a dibujar (un panel por métrica).
    """
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    labels = [display.get(a, a) for a in order]
    colors = sns.color_palette("colorblind", len(order))
    fig, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.6), squeeze=False)
    for ax, metric in zip(axes[0], names):
        long = metrics.assign(label=metrics["aggregator"].map(lambda a: display.get(a, a)))
        sns.boxplot(data=long, x="label", y=metric, order=labels, hue="label", hue_order=labels, palette=colors, legend=False,
                    width=0.55, fliersize=0, ax=ax)
        sns.stripplot(data=long, x="label", y=metric, order=labels, color="black", size=3, alpha=0.55, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel(METRIC_TITLES.get(metric, metric))
        ax.set_title(METRIC_TITLES.get(metric, metric).split(" (")[0])
    fig.suptitle(f"Torneo WSI-MIL: distribución en las {n_partitions} particiones", y=1.02)
    fig.tight_layout()
    return save_figure(fig, base)
