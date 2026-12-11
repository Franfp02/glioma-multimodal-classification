"""Figuras diagnósticas de la firma transcriptómica definitiva (panel compuesto 2x2, curva FDP+(t) y coeficientes).

El panel compuesto reúne, en una cuadrícula 2x2, la curva FDP+(t) con el umbral óptimo ``theta`` (A), los *stability paths*
frente a 1/lambda (B), el UMAP de genes con la firma resaltada (C) y la recurrencia inter-partición de la firma (D).

Los paneles A y B reutilizan las funciones nativas de ``references/Stabl`` (``stabl.stabl.plot_fdr_graph`` y ``plot_stabl_path``):
se llaman sobre el ``Stabl`` ajustado (o reconstruido con :mod:`glioma.models.stabl_snapshot`) y sus trazos se copian al eje del
panel con el estilo del proyecto, porque las funciones nativas no admiten dibujar sobre un eje externo. Los trazos de los
*stability paths* se agrupan en ``LineCollection`` rasterizadas (miles de genes) para que el PDF siga siendo vectorial en ejes y
texto, y ligero.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (backend no interactivo, antes de importar pyplot)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from stabl.stabl import Stabl, plot_fdr_graph, plot_stabl_path  # noqa: E402

from glioma.evaluation.figure_io import OKABE_ITO  # noqa: E402
from glioma.evaluation.final_rnaseq_table import CLASS_LABELS  # noqa: E402

logger = logging.getLogger(__name__)

BLUE, VERMILION, GRAY, BLACK = (OKABE_ITO[k] for k in ("blue", "vermilion", "light_grey", "black"))
STABL_RED = "#C41E3A"  # color nativo de Stabl para los genes estables
ARTIFICIAL_LABELS = {"knockoff": "Knockoffs", "random_permutation": "permutaciones"}


def fdp_curve_axes(ax: plt.Axes, stabl: Stabl, n_selected: int) -> None:
    """Curva FDP+(t) de Stabl (función nativa ``plot_fdr_graph``) con el umbral óptimo ``theta`` marcado sobre ``ax``."""
    native_fig, native_ax = plot_fdr_graph(stabl, show_fig=False)
    curve, optimum = native_ax.get_lines()[:2]
    t_grid, fdp = np.asarray(curve.get_xdata(), dtype=float), np.asarray(curve.get_ydata(), dtype=float)
    theta_line = float(optimum.get_xdata()[0])
    plt.close(native_fig)
    theta, fdp_min = float(stabl.fdr_min_threshold_), float(stabl.min_fdr_)
    ax.plot(t_grid, fdp, color=BLACK, lw=2.0, label=r"$\mathrm{FDP}^{+}(t)$ (sustituto del FDR)")
    ax.axvline(theta_line, color=VERMILION, ls="--", lw=1.6,
               label=rf"$\theta$ = {theta:.2f}  ($\mathrm{{FDP}}^{{+}}_{{\min}}$ = {fdp_min:.2f}; $|\hat{{S}}|$ = {n_selected})")
    if fdp_min <= 1.0:
        ax.plot([theta], [fdp_min], "o", color=VERMILION, ms=8, mec=BLACK, zorder=5)
    ax.set_xlabel(r"Umbral de frecuencia de selección $t$")
    ax.set_ylabel(r"$\mathrm{FDP}^{+}(t)$")
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.5)
    ax.grid(axis="y", color="#DDDDDD", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def fdp_curve_figure(stabl: Stabl, n_selected: int) -> plt.Figure:
    """Figura independiente con la curva FDP+(t) de Stabl y el umbral óptimo ``theta``."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fdp_curve_axes(ax, stabl, n_selected)
    ax.set_title("Curva FDP+(t) de Stabl Adaptive Lasso (100 % de la cohorte de desarrollo limpia (532 pacientes))", fontsize=10)
    fig.tight_layout()
    return fig


def _group_lines(src_ax: plt.Axes) -> dict[tuple, list[np.ndarray]]:
    """Agrupa las líneas de ``src_ax`` por estilo (color, trazo, grosor, etiqueta) como listas de segmentos (x, y)."""
    groups: dict[tuple, list[np.ndarray]] = {}
    for line in src_ax.get_lines():
        key = (line.get_color(), line.get_linestyle(), line.get_linewidth(), line.get_label())
        groups.setdefault(key, []).append(np.column_stack([line.get_xdata(), line.get_ydata()]))
    return groups


def stability_paths_axes(ax: plt.Axes, stabl: Stabl, n_selected: int) -> None:
    """*Stability paths* f_j(lambda) vs 1/lambda de todos los genes (función nativa ``plot_stabl_path``), con el umbral ``theta``."""
    native_fig, native_ax, _, _ = plot_stabl_path(stabl, show_fig=False)
    theta = float(stabl.fdr_min_threshold_)
    handles = []
    for (color, style, width, label), segments in sorted(_group_lines(native_ax).items(), key=lambda kv: kv[0][3] != "Noisy features"):
        if label == "Noisy features":
            kw = dict(colors=GRAY, linewidths=0.5, alpha=0.25, rasterized=True, zorder=1)
            handles.append(Line2D([], [], color=GRAY, lw=1.5, label="Genes no seleccionados"))
        elif label == "Stable features":
            kw = dict(colors=VERMILION, linewidths=1.8, alpha=1.0, zorder=4)
            handles.append(Line2D([], [], color=VERMILION, lw=2, label=rf"Genes de la firma ($|\hat{{S}}|$ = {n_selected})"))
        elif label == "Artificial features":
            kw = dict(colors=BLUE, linewidths=0.5, alpha=0.18, linestyles=":", rasterized=True, zorder=2)
            handles.append(Line2D([], [], color=BLUE, lw=1.2, ls=":", label=f"Variables artificiales ({ARTIFICIAL_LABELS.get(str(stabl.artificial_type), stabl.artificial_type)})"))
        else:  # umbral FDP+ (línea horizontal discontinua)
            kw = dict(colors=BLACK, linewidths=1.6, linestyles="--", zorder=5)
            handles.append(Line2D([], [], color=BLACK, lw=1.6, ls="--", label=rf"Umbral $\theta$ = {theta:.2f}"))
        ax.add_collection(LineCollection(segments, **kw))
    plt.close(native_fig)
    ax.autoscale_view()
    ax.set_xlim(left=0.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"$1/\lambda$ (relativo, $C/C_{\max}$)")
    ax.set_ylabel(r"Frecuencia de selección $f_j(\lambda)$")
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
    ax.grid(axis="y", color="#DDDDDD", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def umap_axes(fig: plt.Figure, ax: plt.Axes, coords: np.ndarray, neglog_p: np.ndarray, selected: np.ndarray, symbols: Sequence[str],
              test_label: str) -> None:
    """UMAP de genes: color y tamaño según ``-log10(p_adj)``; los genes de la firma, grandes, con borde y etiqueta HGNC."""
    vmax = max(float(np.nanmax(neglog_p)), 1e-9)
    norm, cmap = Normalize(0.0, vmax), "viridis"
    order = np.argsort(neglog_p)
    ax.scatter(coords[order, 0], coords[order, 1], c=neglog_p[order], s=2.0 + 24.0 * (neglog_p[order] / vmax), cmap=cmap, norm=norm,
               linewidths=0, alpha=0.8, rasterized=True, zorder=1)
    sel = ax.scatter(coords[selected, 0], coords[selected, 1], c=neglog_p[selected], s=130, cmap=cmap, norm=norm, edgecolors=BLACK,
                     linewidths=1.6, zorder=4)
    texts = [ax.text(coords[i, 0], coords[i, 1], str(symbols[i]), fontsize=8, fontweight="bold", zorder=5,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75)) for i in selected]
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color=BLACK, lw=0.7))
    except ImportError:  # sin ``adjustText`` las etiquetas quedan junto al punto
        logger.warning("adjustText no está instalado: las etiquetas HGNC del UMAP no se reubican")
    cbar = fig.colorbar(sel, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(rf"$-\log_{{10}}(p_{{\mathrm{{adj}}}})$, {test_label} (BH)")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)


def recurrence_axes(ax: plt.Axes, symbols: Sequence[str], frequency: np.ndarray, n_hits: np.ndarray, n_partitions: int) -> None:
    """Proporción de las particiones del torneo en que aparece cada gen de la firma (barras, con ``n/N`` sobre cada una)."""
    pos = np.arange(len(symbols))
    ax.bar(pos, frequency, color=BLUE, edgecolor="black", linewidth=0.6)
    many = len(symbols) > 15
    for p, f, n in zip(pos, frequency, n_hits):
        ax.text(p, f + 0.015, f"{int(n)}/{n_partitions}", ha="center", va="bottom", fontsize=7, rotation=90 if many else 0)
    ax.set_xticks(pos, [str(s) for s in symbols], rotation=60, ha="right", fontsize=8, style="italic")
    ax.set_ylim(0.0, 1.18)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel(f"Proporción de las {n_partitions} particiones del torneo")
    ax.grid(axis="y", color="#DDDDDD", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def diagnostic_panel(stabl: Stabl, n_selected: int, coords: np.ndarray, neglog_p: np.ndarray, selected: np.ndarray, symbols: Sequence[str],
                     test_label: str, recurrence: pd.DataFrame, n_partitions: int, order: Optional[np.ndarray] = None) -> plt.Figure:
    """Panel 2x2 de la firma definitiva: (A) curva FDP+(t), (B) *stability paths*, (C) UMAP de genes y (D) recurrencia en el torneo.

    Args:
        recurrence: ``n_partitions`` y ``frequency`` de cada gen de ``selected`` (mismo orden que ``selected``).
        order: Orden de los genes de la firma en el gráfico (D); por defecto, frecuencia de recurrencia decreciente.
    """
    fig = plt.figure(figsize=(16.0, 13.0), constrained_layout=True)
    (ax_a, ax_b), (ax_c, ax_d) = fig.subplots(2, 2, gridspec_kw={"width_ratios": [1.0, 1.0], "height_ratios": [1.0, 1.15]})
    fdp_curve_axes(ax_a, stabl, n_selected)
    stability_paths_axes(ax_b, stabl, n_selected)
    umap_axes(fig, ax_c, coords, neglog_p, selected, symbols, test_label)
    frequency = recurrence["frequency"].to_numpy()
    idx = np.argsort(-frequency, kind="stable") if order is None else order
    recurrence_axes(ax_d, [symbols[i] for i in selected[idx]], frequency[idx], recurrence["n_partitions"].to_numpy()[idx], n_partitions)
    for ax, letter, title in ((ax_a, "A", "Curva FDP+(t) y umbral óptimo de Stabl"),
                              (ax_b, "B", r"Trayectorias de estabilidad $f_j(\lambda)$ frente a $1/\lambda$"),
                              (ax_c, "C", r"UMAP 2D del transcriptoma ($D = 1 - r_{\mathrm{Spearman}}$)"),
                              (ax_d, "D", f"Recurrencia de la firma en las {n_partitions} particiones del torneo")):
        ax.set_title(f"{letter}. {title}", fontsize=11.5, loc="left", fontweight="bold")
    return fig


def coefficients_figure(signature: pd.DataFrame, classes: Sequence[str]) -> plt.Figure:
    """Mapa de calor de los coeficientes ``beta_{c,j}`` de la regresión logística multinomial L2 (un vector por clase)."""
    cols = [f"coef_{c}" for c in classes]
    if signature[cols].isna().all().all():
        raise ValueError("El clasificador de la firma no es lineal: no hay coeficientes que dibujar")
    data = signature.set_index("gene_symbol")[cols].rename(columns=dict(zip(cols, [CLASS_LABELS.get(c, c) for c in classes])))
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(classes), 1.8 + 0.34 * len(data)))
    limit = float(np.abs(data.to_numpy()).max())
    sns.heatmap(data, cmap="vlag", center=0.0, vmin=-limit, vmax=limit, annot=True, fmt=".2f", linewidths=0.5, linecolor="white",
                cbar_kws={"label": r"$\beta_{c,j}$ (unidades Z-score, logit multinomial)"}, ax=ax, annot_kws={"fontsize": 8})
    ax.set_xlabel("Clase molecular")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8, rotation=0)
    ax.set_title(r"Coeficientes de la regresión logística $\ell_2$ sobre la firma", fontsize=10)
    fig.tight_layout()
    return fig
