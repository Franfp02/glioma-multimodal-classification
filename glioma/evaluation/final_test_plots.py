"""Paneles ROC / PR del conjunto de prueba independiente: curva Macro OvR de la muestra original con banda de IC 95 % por *bootstrap* estratificado.

Cada panel es una rejilla ``modelos x 2`` (columna izquierda ROC, derecha PR). La línea gruesa es la curva Macro OvR de la muestra original
(media de las curvas One-vs-Rest de las clases sobre una malla común) y la banda sombreada son los percentiles 2.5 y 97.5 de las
curvas de las réplicas *bootstrap*, calculados punto a punto en la malla. La referencia del ROC es la diagonal de azar y la del PR la
prevalencia media de clase (precisión esperada de un clasificador aleatorio en el promedio Macro OvR). Paleta Okabe-Ito
(apta para daltonismo) y salida PNG 300 ppp + PDF vectorial en ``results/plots/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (ejecución sin pantalla)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from glioma.evaluation.figure_io import OKABE_ITO, save_figure  # noqa: E402

MODEL_COLORS: dict[str, str] = {"rna": OKABE_ITO["blue"], "panel1": OKABE_ITO["orange"], "panel2": OKABE_ITO["green"],
                                "wsi": OKABE_ITO["vermilion"], "mm": OKABE_ITO["black"]}


@dataclass
class ModelCurves:
    """Curvas de un modelo: estimación puntual, banda del IC 95 % y títulos de las dos columnas.

    Attributes:
        label: Nombre del modelo (fila del panel).
        color: Color de línea y banda.
        roc: ``(curva, inferior, superior)`` con la TPR sobre la malla de FPR.
        pr: ``(curva, inferior, superior)`` con la precisión sobre la malla de recall.
        auroc_text: Texto ``Puntual (IC 95%: a-b)`` del AUROC.
        auprc_text: Texto equivalente del AUCPRC.
    """

    label: str
    color: str
    roc: tuple[np.ndarray, np.ndarray, np.ndarray]
    pr: tuple[np.ndarray, np.ndarray, np.ndarray]
    auroc_text: str
    auprc_text: str


def _draw(ax: plt.Axes, grid: np.ndarray, curves: tuple[np.ndarray, np.ndarray, np.ndarray], color: str) -> None:
    """Línea gruesa de la curva puntual con la banda sombreada del IC 95 %."""
    curve, low, high = curves
    ax.fill_between(grid, low, high, color=color, alpha=0.25, linewidth=0, label="IC 95 % (bootstrap)")
    ax.plot(grid, curve, color=color, linewidth=2.6, label="Macro OvR")


def roc_pr_panel(models: Sequence[ModelCurves], fpr_grid: np.ndarray, recall_grid: np.ndarray, mean_prevalence: float, base: Path,
                 suptitle: str) -> list[Path]:
    """Panel ``len(models) x 2`` (ROC y PR) guardado como ``<base>.png`` y ``<base>.pdf``.

    Args:
        models: Una entrada por fila.
        fpr_grid, recall_grid: Mallas de las curvas.
        mean_prevalence: Prevalencia media de las clases (referencia del PR).
        base: Ruta sin extensión.
        suptitle: Título general.
    """
    fig, axes = plt.subplots(len(models), 2, figsize=(9.2, 3.5 * len(models)), squeeze=False, constrained_layout=True)
    for row, model in enumerate(models):
        ax_roc, ax_pr = axes[row]
        _draw(ax_roc, fpr_grid, model.roc, model.color)
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color=OKABE_ITO["light_grey"], linewidth=1.2, label="Azar")
        ax_roc.set(xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos", xlim=(0, 1), ylim=(0, 1.02))
        ax_roc.set_title(f"{model.label}\nMacro OvR AUROC: {model.auroc_text}", fontsize=10)
        _draw(ax_pr, recall_grid, model.pr, model.color)
        ax_pr.axhline(mean_prevalence, linestyle="--", color=OKABE_ITO["light_grey"], linewidth=1.2,
                      label=f"Prevalencia media ({mean_prevalence:.2f})")
        ax_pr.set(xlabel="Exhaustividad (recall)", ylabel="Precisión", xlim=(0, 1), ylim=(0, 1.02))
        ax_pr.set_title(f"{model.label}\nMacro OvR AUCPRC: {model.auprc_text}", fontsize=10)
        for ax in (ax_roc, ax_pr):
            ax.grid(alpha=0.25)
            ax.legend(loc="lower right" if ax is ax_roc else "lower left", fontsize=8, frameon=False)
    fig.suptitle(suptitle, fontsize=12)
    return save_figure(fig, base)
