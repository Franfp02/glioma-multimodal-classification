"""Figuras del EDA transcriptómico (backend headless; PDF vectorial + PNG a 300 dpi en ``results/plots/``)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from typing import Optional  # noqa: E402

from glioma.evaluation.plot_labels import CLASS_VARIABLE, DEFAULT_LABELS, PlotLabels  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def _palette(levels: list[str]) -> dict[str, tuple[float, float, float]]:
    """Paleta daltónica-friendly (seaborn ``colorblind``) por nivel."""
    return dict(zip(levels, sns.color_palette("colorblind", max(len(levels), 3))))


def plot_library_sizes(sizes: pd.Series, classes: pd.Series, min_reads: float, labels: PlotLabels = DEFAULT_LABELS) -> plt.Figure:
    """Gráfico 1: barras de tamaños de librería (ordenadas) con la línea de corte."""
    order = sizes.sort_values().index
    pal = _palette(sorted(classes.unique()))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(range(len(order)), sizes[order] / 1e6, color=[pal[classes[s]] for s in order], width=0.9, linewidth=0)
    ax.axhline(min_reads / 1e6, color="crimson", ls="--", lw=1.5, label=f"Corte = {min_reads / 1e6:g} M lecturas")
    n_fail = int((sizes < min_reads).sum())
    ax.set(xlabel=f"Muestras de entrenamiento (n = {len(sizes)}, ordenadas)", ylabel="Tamaño de librería (millones de lecturas)",
           title=f"Profundidad de secuenciación: {n_fail} muestras por debajo del corte", xticks=[])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in pal.values()]
    ax.legend(handles + [ax.lines[0]], [*(labels.level(CLASS_VARIABLE, k) for k in pal), ax.lines[0].get_label()], frameon=False, ncol=2,
              fontsize=8, title=labels.var(CLASS_VARIABLE), title_fontsize=8)
    return fig


def plot_confounding(table: pd.DataFrame, variable: str, target: str, p_text: str, labels: PlotLabels = DEFAULT_LABELS) -> plt.Figure:
    """Gráfico 2: barras apiladas (%) de la clase molecular por nivel de ``variable`` (n sobre cada barra)."""
    props = table.div(table.sum(axis=1), axis=0) * 100
    pal = _palette(list(table.columns))
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(table) + 2), 4.5))
    bottom = np.zeros(len(table))
    for cls in table.columns:
        ax.bar(range(len(table)), props[cls], bottom=bottom, color=pal[cls], label=labels.level(target, cls), edgecolor="white", linewidth=0.5)
        for i, (value, base) in enumerate(zip(props[cls], bottom)):
            if value >= 6:
                ax.text(i, base + value / 2, f"{value:.0f}%", ha="center", va="center", fontsize=8, color="white")
        bottom += props[cls].to_numpy()
    for i, n in enumerate(table.sum(axis=1)):
        ax.text(i, 101, f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set(xticks=range(len(table)), xticklabels=[labels.level(variable, v) for v in table.index], ylim=(0, 108),
           xlabel=labels.var(variable), ylabel=f"% de {labels.var(target).lower()}",
           title=f"{labels.var(target)} por {labels.var(variable).lower()}\n{p_text}")
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left", title=labels.var(target))
    return fig


def plot_pca(scores: np.ndarray, var_ratio: np.ndarray, classes: np.ndarray, centers: np.ndarray, snr: float,
             outliers: np.ndarray, outlier_label: str = "Outlier LOO", labels: PlotLabels = DEFAULT_LABELS,
             center_variable: str = "Centro_Secuenciacion") -> plt.Figure:
    """Gráfico 3A: PC1 vs PC2 (color = clase molecular, forma = centro de secuenciación; aro = outlier LOO).

    El SNR global se muestra como métrica descriptiva (sin umbral fijo: no es transferible a cohortes grandes).
    """
    cls_pal = _palette(sorted(set(classes)))
    center_levels = sorted(set(centers))
    marker = {c: MARKERS[i % len(MARKERS)] for i, c in enumerate(center_levels)}
    fig, ax = plt.subplots(figsize=(7, 6))
    for cls in cls_pal:
        for center in center_levels:
            mask = (classes == cls) & (centers == center)
            if mask.any():
                ax.scatter(scores[mask, 0], scores[mask, 1], color=cls_pal[cls], marker=marker[center], s=28, alpha=0.8,
                           edgecolor="white", linewidth=0.3, label=f"{labels.level(CLASS_VARIABLE, cls)} | {labels.level(center_variable, center)}")
    if outliers.any():
        ax.scatter(scores[outliers, 0], scores[outliers, 1], facecolors="none", edgecolors="black", s=110, linewidth=1.2,
                   label=f"{outlier_label} (n={int(outliers.sum())})")
    ax.set(xlabel=f"PC1 ({var_ratio[0] * 100:.1f} % var.)", ylabel=f"PC2 ({var_ratio[1] * 100:.1f} % var.)",
           title=f"PCA (genes filtrados, TMM, log2-CPM, Z-score) | SNR = {snr:.2f} dB")
    ax.title.set_fontsize(9)
    ax.legend(frameon=False, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left",
              title=f"{labels.var(CLASS_VARIABLE)} | {labels.var(center_variable)}", title_fontsize=7)
    return fig


def plot_delta_snr(delta: pd.Series, candidates: Optional[set[str]] = None, robust_threshold_db: Optional[float] = None) -> plt.Figure:
    """Gráfico 3B: ΔSNR (LOO) ordenado por muestra, con el umbral robusto z_MAD.

    Naranja = candidato del consenso robusto (z_MAD y Mahalanobis estratificado).
    """
    candidates = candidates or set()
    ordered = delta.sort_values(ascending=False)
    colors = ["#E69F00" if s in candidates else "#7f7f7f" for s in ordered.index]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(len(ordered)), ordered.to_numpy(), color=colors, width=0.9, linewidth=0)
    ax.axhline(0, color="black", lw=0.6)
    if robust_threshold_db is not None:
        ax.axhline(robust_threshold_db, color="#E69F00", ls="--", lw=1.3, label=rf"umbral $z_{{\mathrm{{MAD}}}}$ = {robust_threshold_db:.3f} dB")
        ax.legend(frameon=False, title=rf"{len(candidates)} candidatos (naranja) = $z_{{\mathrm{{MAD}}}}$ y Mahalanobis estratificado", loc="upper right")
    ax.set(xlabel="Muestras (ordenadas por ΔSNR)", ylabel="ΔSNR = SNR(sin muestra) − SNR global (dB)", xticks=[],
           title=f"Leave-One-Out (máx. ΔSNR = {ordered.max():.3f} dB)")
    return fig


def plot_pvca(percent: pd.Series, n_components: int, cumulative: float, note: str = "", labels: PlotLabels = DEFAULT_LABELS) -> plt.Figure:
    """Gráfico 4: varianza explicada (%) por factor, con el porcentaje exacto sobre cada barra."""
    tick_labels = [labels.term(name, " ×\n") for name in percent.index]
    colors = ["#bbbbbb" if name == "Residual" else c for name, c in zip(percent.index, sns.color_palette("colorblind", len(percent)))]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(range(len(percent)), percent.to_numpy(), color=colors)
    for bar, value in zip(bars, percent):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5, f"{value:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set(xticks=range(len(percent)), ylabel="Varianza explicada ponderada (%)", ylim=(0, max(percent.max() * 1.15, 5)),
           title=f"PVCA (LMM REML): {n_components} PCs, {cumulative * 100:.1f} % de varianza acumulada" + (f"\n{note}" if note else ""))
    ax.set_xticklabels(tick_labels, fontsize=8, rotation=25, ha="right")
    return fig


def plot_association(mats: dict[str, pd.DataFrame], labels: PlotLabels = DEFAULT_LABELS) -> plt.Figure:
    """Gráfico 5: V de Cramér corregida (simétrica) y U de Theil dirigida (fila explicada por columna).

    Ambas matrices comparten el orden de variables: las etiquetas de fila solo se dibujan en el panel izquierdo y el
    derecho las hereda (evita el solapamiento de nombres largos con el panel vecino).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.6), constrained_layout=True)
    panels = ((mats["cramers_v_bc"], "V de Cramér (corrección de sesgo)", "YlOrRd"),
              (mats["theil_u"], "U de Theil dirigida: U(fila | columna)\n1 = la columna determina por completo la fila (filas como en el panel izquierdo)", "PuBu"))
    for i, (ax, (matrix, title, cmap)) in enumerate(zip(axes, panels)):
        matrix = matrix.rename(index=labels.var, columns=labels.var)
        sns.heatmap(matrix, annot=True, fmt=".2f", vmin=0, vmax=1, cmap=cmap, square=True, linewidths=0.5, cbar_kws={"shrink": 0.7},
                    yticklabels=(i == 0), ax=ax)
        ax.set_title(title, fontsize=10)
        if i > 0:
            ax.tick_params(axis="y", left=False)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    fig.suptitle(f"Asociación categórica entre factores técnicos y {labels.var(CLASS_VARIABLE).lower()} (cohorte de entrenamiento)")
    return fig
