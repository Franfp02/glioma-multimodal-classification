"""Curvas de entrenamiento (pérdida y AUROC de validación por época) de los modelos definitivos con *early stopping*."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Sequence  # noqa: E402

from glioma.evaluation.figure_io import OKABE_ITO, save_figure  # noqa: E402


def training_curves_figure(history: Sequence[dict[str, Any]], best_epoch: int, title: str, base: Path) -> list[Path]:
    """Dos paneles (pérdida de entrenamiento y validación; AUROC por paciente de validación) con la mejor época marcada.

    Args:
        history: Historia por época de :class:`glioma.models.mil_training.FitResult` (``epoch``, ``train_loss``, ``val_loss``, ``val_auroc``).
        best_epoch: Época cuyos pesos se restauran.
        title: Título general de la figura.
        base: Ruta de destino sin extensión (se escriben PNG a 300 ppp y PDF).

    Returns:
        Rutas escritas.
    """
    frame = pd.DataFrame(list(history))
    fig, (ax_loss, ax_auc) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    ax_loss.plot(frame["epoch"], frame["train_loss"], color=OKABE_ITO["blue"], label="Entrenamiento")
    ax_loss.plot(frame["epoch"], frame["val_loss"], color=OKABE_ITO["orange"], label="Validación")
    ax_auc.plot(frame["epoch"], frame["val_auroc"], color=OKABE_ITO["green"], label="AUROC de validación (paciente)")
    for ax in (ax_loss, ax_auc):
        ax.axvline(best_epoch, color="0.4", linestyle="--", linewidth=1, label=f"Mejor época ({best_epoch})")
        ax.set_xlabel("Época")
        ax.legend(frameon=False, fontsize=8)
    ax_loss.set_ylabel("Pérdida de entropía cruzada")
    ax_auc.set_ylabel("AUROC Macro OvR")
    fig.suptitle(title, fontsize=11)
    return save_figure(fig, base)
