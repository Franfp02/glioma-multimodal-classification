"""Figura 2x2 de la auditoría de ruido técnico: PCA (firma y Subpanel 2), partición de varianza apilada al 100 % y barras de SAR."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (ejecución sin pantalla)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from glioma.evaluation.figure_io import save_figure  # noqa: E402

CLASS_COLORS: dict[str, str] = {"IDH_WT": "#D55E00", "IDH_Mut_Codel": "#0072B2", "IDH_Mut_Noncodel": "#009E73"}
CENTRE_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v")
VARIANCE_COLORS: dict[str, str] = {"pct_clase": "#0072B2", "pct_centro": "#E69F00", "pct_residual": "#BDBDBD"}
VARIANCE_LABELS: dict[str, str] = {"pct_clase": "Clase molecular", "pct_centro": "Centro de secuenciación", "pct_residual": "Residuo"}
GROUP_COLORS: tuple[str, ...] = ("#009E73", "#CC79A7", "#56B4E9")


def pca_panel(ax: plt.Axes, pca: Mapping[str, Any], meta: pd.DataFrame, title: str, centres: Sequence[str]) -> None:
    """Dispersión PC1-PC2 coloreada por clase molecular, con forma de marcador por centro y el cociente ``SNR_batch`` en el título."""
    scores = pca["scores"]
    for ci, centre in enumerate(centres):
        for cls, color in CLASS_COLORS.items():
            mask = ((meta["Centro_Secuenciacion"] == centre) & (meta["Clase_Molecular"] == cls)).to_numpy()
            if mask.any():
                ax.scatter(scores[mask, 0], scores[mask, 1], s=22, c=color, marker=CENTRE_MARKERS[ci % len(CENTRE_MARKERS)], alpha=0.7,
                           edgecolors="white", linewidths=0.3)
    ax.set_xlabel(f"PC1 ({100 * pca['explained'][0]:.1f} % var.)")
    ax.set_ylabel(f"PC2 ({100 * pca['explained'][1]:.1f} % var.)")
    ax.set_title(f"{title}\nSNR = {pca['snr']:.2f}", fontsize=10)
    ax.grid(alpha=0.2)


def _layout(table: pd.DataFrame, group_names: Mapping[str, str], key: str, columns: Sequence[str]) -> tuple[list[str], np.ndarray, list[tuple[str, int, int]]]:
    """Etiquetas, valores de ``columns`` y tramos por grupo: cada grupo empieza con la barra de mediana y sigue con sus genes de mayor a menor ``key``."""
    labels, rows, spans = [], [], []
    for group in group_names:
        sub = table[table["group"] == group].sort_values(key, ascending=False)
        spans.append((group, len(labels), len(labels) + len(sub) + 1))
        labels += ["mediana"] + sub["gene_symbol"].tolist()
        rows += [sub[list(columns)].median().to_numpy()] + list(sub[list(columns)].to_numpy())
    return labels, np.asarray(rows, dtype=float), spans


def _decorate(ax: plt.Axes, labels: list[str], spans: list[tuple[str, int, int]], group_names: Mapping[str, str]) -> None:
    """Etiquetas de gen, banda por grupo y rótulo de grupo."""
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    for i, (group, lo, hi) in enumerate(spans):
        ax.axvspan(lo - 0.5, hi - 0.5, color=GROUP_COLORS[i % len(GROUP_COLORS)], alpha=0.08)
        ax.annotate(group_names[group], ((lo + hi - 1) / 2, 1.01), xycoords=("data", "axes fraction"), ha="center", fontsize=8)
    ax.set_xlim(-0.6, len(labels) - 0.4)


def variance_panel(ax: plt.Axes, variance: pd.DataFrame, group_names: Mapping[str, str]) -> None:
    """Barras apiladas al 100 % de ``pct_clase``, ``pct_centro`` y ``pct_residual`` por gen (la primera barra de cada grupo es la mediana)."""
    cols = list(VARIANCE_COLORS)
    labels, matrix, spans = _layout(variance, group_names, "pct_clase", cols)
    matrix = 100.0 * matrix / matrix.sum(axis=1, keepdims=True)           # las medianas por componente no suman el 100 %: se renormalizan
    bottom = np.zeros(len(matrix))
    for j, col in enumerate(cols):
        ax.bar(range(len(matrix)), matrix[:, j], bottom=bottom, color=VARIANCE_COLORS[col], width=0.85, label=VARIANCE_LABELS[col])
        bottom += matrix[:, j]
    _decorate(ax, labels, spans, group_names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Varianza explicada (%)")
    ax.set_title("variancePartition (REML): Clase + Centro + residuo", fontsize=10, pad=18)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)


def sar_panel(ax: plt.Axes, table: pd.DataFrame, group_names: Mapping[str, str]) -> None:
    """SAR por gen en escala logarítmica (la primera barra de cada grupo es la mediana) y línea de SAR = 1."""
    labels, values, spans = _layout(table, group_names, "sar", ["sar"])
    colors = [GROUP_COLORS[i % len(GROUP_COLORS)] for i, (_, lo, hi) in enumerate(spans) for _ in range(lo, hi)]
    ax.bar(range(len(values)), values[:, 0], color=colors, width=0.85, edgecolor=["black" if lb == "mediana" else "none" for lb in labels])
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.set_yscale("log")
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if values.min() / 1.5 <= t <= values.max() * 1.5]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    _decorate(ax, labels, spans, group_names)
    ax.set_ylabel("SAR = |Δmediana clase| / (|Δmediana centro| + ε)")
    ax.set_title("Cociente señal / artefacto (SAR)", fontsize=10, pad=18)


def audit_figure(pca: Mapping[str, Mapping[str, Any]], meta: pd.DataFrame, centres: Sequence[str], variance: pd.DataFrame, sar: pd.DataFrame,
                 group_names: Mapping[str, str], base: Path) -> list[Path]:
    """Figura ``2x2`` (a: PCA firma, b: PCA Subpanel 2, c: varianza apilada, d: SAR) guardada como PNG y PDF."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))
    names = list(group_names)
    for ax, key, tag in zip(axes[0], names, "ab"):
        pca_panel(ax, pca[key], meta, f"({tag}) PCA: {group_names[key]}", centres)
    class_handles = [Line2D([], [], marker="o", ls="", color=c, label=k.replace("_", " ")) for k, c in CLASS_COLORS.items()]
    centre_handles = [Line2D([], [], marker=CENTRE_MARKERS[i % len(CENTRE_MARKERS)], ls="", color="grey", label=f"Centro {c}") for i, c in enumerate(centres)]
    axes[0, 1].legend(handles=class_handles + centre_handles, fontsize=8, loc="best", framealpha=0.9)
    variance_panel(axes[1, 0], variance, group_names)
    sar_panel(axes[1, 1], sar, group_names)
    axes[1, 0].set_title("(c) " + axes[1, 0].get_title(), fontsize=10, pad=18)
    axes[1, 1].set_title("(d) " + axes[1, 1].get_title(), fontsize=10, pad=18)
    fig.suptitle(f"Auditoría de ruido técnico de la cohorte de desarrollo (n = {len(meta)} pacientes)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save_figure(fig, base)
