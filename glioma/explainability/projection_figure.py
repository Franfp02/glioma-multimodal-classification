"""Figura A4 de dos paneles (PCA | UMAP) de los embeddings de lámina: color = clase molecular, marcador = TSS, leyendas bajo los ejes.

Reutiliza la paleta oficial de clases (``CLASS_COLORS``, también usada en las figuras de auditoría) y el guardado de publicación de los paneles de
explicabilidad (:func:`glioma.explainability.panel_figure.save_panel`: PNG a 300 ppp y PDF vectorial con el ``figsize`` exacto, sin guiones bajos en el texto).
"""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (servidor SSH sin pantalla)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from glioma.evaluation.batch_audit_plots import CLASS_COLORS  # noqa: E402

NEUTRAL_FILL: str = "#BDBDBD"


def _scatter(ax: plt.Axes, xy: np.ndarray, classes: np.ndarray, groups: np.ndarray, markers: dict[str, str], fig_cfg: dict[str, Any]) -> None:
    """Un ``scatter`` por (clase, grupo de TSS): relleno translúcido y borde fino opaco."""
    for cls, color in CLASS_COLORS.items():
        for group, marker in markers.items():
            mask = (classes == cls) & (groups == group)
            if mask.any():
                ax.scatter(xy[mask, 0], xy[mask, 1], s=float(fig_cfg["point_size"]), marker=marker, facecolors=[to_rgba(color, float(fig_cfg["alpha"]))],
                           edgecolors=fig_cfg["edge_color"], linewidths=float(fig_cfg["edge_lw"]), zorder=3)
    ax.grid(alpha=0.2, linewidth=0.4)
    ax.tick_params(labelsize=float(fig_cfg["font_size"]) - 0.5, length=2, width=0.4)


def compose_projection_figure(pca_xy: np.ndarray, explained: Sequence[float], umap_xy: np.ndarray, neighbors: int, metric: str, classes: np.ndarray,
                              groups: np.ndarray, tss_legend: Sequence[tuple[str, int]], marker_cycle: Sequence[str], fig_cfg: dict[str, Any]) -> plt.Figure:
    """Figura con PCA (izquierda) y UMAP (derecha) y dos leyendas (clase molecular y TSS, con ``n``) fuera del área de datos.

    Raises:
        ValueError: Si no hay marcadores para todos los grupos o las formas no coinciden.
    """
    n = len(classes)
    if not (len(pca_xy) == len(umap_xy) == len(groups) == n) or len(marker_cycle) < len(tss_legend):
        raise ValueError("Formas incoherentes o marcadores insuficientes para los grupos de TSS")
    font = float(fig_cfg["font_size"])
    markers = {group: marker_cycle[i] for i, (group, _) in enumerate(tss_legend)}
    fig, (ax_pca, ax_umap) = plt.subplots(1, 2, figsize=(float(fig_cfg["width_in"]), float(fig_cfg["height_in"])), dpi=300)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.92, bottom=0.31, wspace=0.26)
    _scatter(ax_pca, pca_xy, classes, groups, markers, fig_cfg)
    _scatter(ax_umap, umap_xy, classes, groups, markers, fig_cfg)
    ax_pca.set_xlabel(f"PC1 ({100 * explained[0]:.1f} % var.)", fontsize=font)
    ax_pca.set_ylabel(f"PC2 ({100 * explained[1]:.1f} % var.)", fontsize=font)
    ax_pca.set_title("A  PCA (z-score)", fontsize=font + 1, loc="left", fontweight="bold")
    ax_umap.set_xlabel("UMAP 1", fontsize=font)
    ax_umap.set_ylabel("UMAP 2", fontsize=font)
    ax_umap.set_title(f"B  UMAP ({metric}, k = {neighbors})", fontsize=font + 1, loc="left", fontweight="bold")
    class_handles = [Line2D([], [], marker="o", ls="", markersize=5, markerfacecolor=to_rgba(color, float(fig_cfg["alpha"])), markeredgecolor=fig_cfg["edge_color"],
                            markeredgewidth=float(fig_cfg["edge_lw"]), label=f"{cls.replace('_', ' ')} (n={int((classes == cls).sum())})") for cls, color in CLASS_COLORS.items()]
    tss_handles = [Line2D([], [], marker=markers[g], ls="", markersize=5, markerfacecolor=NEUTRAL_FILL, markeredgecolor=fig_cfg["edge_color"],
                          markeredgewidth=float(fig_cfg["edge_lw"]), label=f"{g} (n={c})") for g, c in tss_legend]
    left, right = ax_pca.get_position().x0, ax_umap.get_position().x0
    fig.legend(handles=class_handles, title="Clase molecular", loc="upper left", bbox_to_anchor=(left, 0.175), frameon=False, fontsize=font, title_fontsize=font,
               alignment="left", handletextpad=0.4, labelspacing=0.35)
    fig.legend(handles=tss_handles, title="TSS (hospital de origen)", loc="upper left", bbox_to_anchor=(right, 0.175), frameon=False, fontsize=font, title_fontsize=font,
               alignment="left", ncol=2, handletextpad=0.4, labelspacing=0.35, columnspacing=1.2)
    return fig
