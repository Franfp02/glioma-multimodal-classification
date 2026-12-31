"""Panel de interpretación biológica: curvas de ES del GSEA de las rutas con genes de la firma y red gen-ruta (``cnetplot`` con networkx)."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (ejecución sin pantalla)
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize, to_rgba  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from glioma.evaluation.batch_audit_plots import CLASS_COLORS  # noqa: E402
from glioma.evaluation.figure_io import save_figure  # noqa: E402
from glioma.evaluation.gsea_audit import es_curve  # noqa: E402

CONTRAST_LABELS: dict[str, str] = {"IDH_WT": "IDH WT", "IDH_Mut_Codel": "IDH Mut Codel", "IDH_Mut_Noncodel": "IDH Mut Non-codel"}
SIZE_TICKS: tuple[int, ...] = (2, 5, 10, 20)


def pathway_label(term: str, width: int = 26, max_chars: int = 60) -> str:
    """Nombre legible de una ruta de MSigDB: sin prefijo de colección, en minúsculas y partido en líneas."""
    name = term.split("_", 1)[1] if "_" in term else term
    return textwrap.fill(name.replace("_", " ").lower()[:max_chars], width)


def curve_panel(ax: plt.Axes, ranking: pd.Series, members: set[str], row: pd.Series, signature_symbols: Sequence[str], exponent: float) -> None:
    """Curva de ES de una ruta con las posiciones de sus genes (marcas grises) y de los genes de la firma (marcas de color y rótulo)."""
    curve = es_curve(ranking, members, exponent)
    color = CLASS_COLORS.get(row["contrast"], "#0072B2")
    ax.plot(curve["running"], color=color, lw=2)
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(curve["peak"], color=color, lw=0.8, ls=":")
    low = min(curve["running"].min(), 0)
    ax.vlines(curve["hits"], low - 0.04 * (curve["running"].max() - low), low, color="#7F7F7F", lw=0.4)
    names = ranking.sort_values(ascending=False, kind="mergesort").index
    for k, symbol in enumerate(s for s in signature_symbols if s in members and s in names):
        pos = int(np.flatnonzero(names == symbol)[0])
        ax.vlines(pos, low - 0.2 * (curve["running"].max() - low), low, color="#D55E00", lw=1.6)
        ax.annotate(symbol, (pos, low - 0.2 * (curve["running"].max() - low)), fontsize=7, color="#D55E00", rotation=90, va="top", ha="center")
    ax.set_title(f"{row['contrast'].replace('_', ' ')} | {row['collection']}\n{pathway_label(row['term'], 48)}\n"
                 f"NES = {row['nes']:.2f}, FDR = {row['p_adjust']:.1e}", fontsize=8)
    ax.set_xlabel("Posición en el ranking S_g", fontsize=8)
    ax.set_ylabel("Enrichment score", fontsize=8)
    ax.margins(y=0.35)
    ax.tick_params(labelsize=7)


def gene_contrasts(pathways: pd.DataFrame) -> dict[str, str]:
    """Contraste (clase) de la ruta de menor FDR enlazada a cada gen de la firma; los genes sin ruta no aparecen."""
    out: dict[str, str] = {}
    for r in pathways.sort_values("p_adjust", kind="mergesort").itertuples(index=False):
        for gene in r.signature_genes.split(";"):
            out.setdefault(gene, r.contrast)
    return out


def _path_size(minus_log_fdr: float) -> float:
    """Área del nodo cuadrado (pt^2) en función de ``-log10(FDR)`` (saturada en 20)."""
    return 60 + 25 * min(minus_log_fdr, 20.0)


def cnet_panel(ax: plt.Axes, pathways: pd.DataFrame, signature_symbols: Sequence[str], gene_logfc: pd.DataFrame, seed: int) -> tuple[Normalize, str]:
    """Red bipartita gen-ruta.

    Rutas (cuadrados): relleno claro y borde del color de la clase de su contraste; área proporcional a ``-log10(FDR)``. Genes (círculos):
    color según el log2FC de limma (la clase frente al resto) del contraste de las rutas con las que están enlazados, con el borde del color de esa
    clase; los genes sin ruta enlazada se dibujan vacíos.

    Args:
        pathways: Rutas de la red (``contrast``, ``collection``, ``term``, ``p_adjust``, ``signature_genes``).
        signature_symbols: Genes de la firma.
        gene_logfc: log2FC de limma por gen (índice = símbolo) y contraste (columnas = nombres de clase).
        seed: Semilla del *layout*.

    Returns:
        ``(Normalize, nombre del mapa de color)`` de la escala divergente de los genes.
    """
    graph = nx.Graph()
    graph.add_nodes_from(signature_symbols, kind="gene")
    for r in pathways.itertuples(index=False):
        node = f"{r.contrast}|{r.collection}:{r.term}"
        graph.add_node(node, kind="path", size=-np.log10(max(r.p_adjust, 1e-300)), contrast=r.contrast, label=pathway_label(r.term, 22, 50))
        graph.add_edges_from((node, g) for g in r.signature_genes.split(";"))
    genes = [n for n, d in graph.nodes(data=True) if d["kind"] == "gene"]
    ring = {g: (1.6 * np.cos(2 * np.pi * i / len(genes)), 1.6 * np.sin(2 * np.pi * i / len(genes))) for i, g in enumerate(genes)}
    rng = np.random.default_rng(seed)
    start = {n: 0.4 * np.mean([ring[g] for g in graph[n]], axis=0) + rng.normal(scale=0.15, size=2) for n in graph if n not in ring}
    pos = nx.spring_layout(graph, pos={**ring, **start}, fixed=genes, k=0.9, seed=seed, iterations=400)
    paths = [n for n, d in graph.nodes(data=True) if d["kind"] == "path"]
    linked = gene_contrasts(pathways)
    values = {g: float(gene_logfc.loc[g, linked[g]]) for g in genes if g in linked}
    limit = max(max((abs(v) for v in values.values()), default=0.0), 1e-6)
    norm, cmap = Normalize(-limit, limit), plt.get_cmap("RdBu_r")
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#7F7F7F", width=0.8, alpha=0.6)
    nx.draw_networkx_nodes(graph, pos, nodelist=paths, node_shape="s", ax=ax, linewidths=1.6, node_size=[_path_size(graph.nodes[n]["size"]) for n in paths],
                           node_color=[to_rgba(CLASS_COLORS[graph.nodes[n]["contrast"]], 0.45) for n in paths],
                           edgecolors=[CLASS_COLORS[graph.nodes[n]["contrast"]] for n in paths])
    nx.draw_networkx_nodes(graph, pos, nodelist=genes, ax=ax, node_size=420, linewidths=2.2,
                           node_color=[cmap(norm(values[g])) if g in values else "white" for g in genes],
                           edgecolors=[CLASS_COLORS[linked[g]] if g in linked else "#7F7F7F" for g in genes])
    for gene in genes:
        ax.annotate(gene, pos[gene], fontsize=7, fontweight="bold", ha="center", va="bottom", xytext=(0, 11), textcoords="offset points",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.75})
    for node in paths:
        x, y = pos[node]
        ax.annotate(graph.nodes[node]["label"], (x, y), fontsize=6, ha="center", va="top", xytext=(0, -6), textcoords="offset points")
    ax.set_title("Red gen-ruta (cnetplot): genes de la firma y rutas con FDR < 0.05", fontsize=10)
    ax.axis("off")
    return norm, "RdBu_r"


def legend_block(fig: plt.Figure, slots: Sequence[plt.Axes], norm: Normalize, cmap: str, contrasts: Sequence[str], unlinked: bool) -> None:
    """Leyenda del panel de red en tres ranuras: clases moleculares, tamaño por ``-log10(FDR)`` y barra de color del log2FC."""
    for ax in slots:
        ax.axis("off")
    handles = [Patch(facecolor=to_rgba(CLASS_COLORS[c], 0.45), edgecolor=CLASS_COLORS[c], linewidth=1.6, label=CONTRAST_LABELS[c]) for c in contrasts]
    if unlinked:
        handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="#7F7F7F", markeredgewidth=1.5, markersize=9,
                              label="Gen sin ruta enlazada"))
    slots[0].legend(handles=handles, loc="center", frameon=False, fontsize=8, title="Clase molecular del contraste\n(caja = ruta; borde del gen)",
                    title_fontsize=8, alignment="center")
    sizes = [Line2D([], [], marker="s", linestyle="", markerfacecolor="#D9D9D9", markeredgecolor="black", markeredgewidth=0.6,
                    markersize=float(np.sqrt(_path_size(v))), label=("≥ 20" if v == 20 else str(v))) for v in SIZE_TICKS]
    slots[1].legend(handles=sizes, loc="center", bbox_to_anchor=(0.5, 0.36), frameon=False, fontsize=8, ncol=len(sizes), columnspacing=1.5,
                    handletextpad=0.9)
    slots[1].text(0.5, 0.78, "Tamaño de la ruta: -log10(FDR)", transform=slots[1].transAxes, ha="center", va="center", fontsize=8)
    cax = slots[2].inset_axes([0.06, 0.55, 0.88, 0.14])
    bar = fig.colorbar(ScalarMappable(norm, cmap), cax=cax, orientation="horizontal")
    bar.set_label("log2FC limma\n(contraste de las rutas enlazadas, clase vs resto)", fontsize=8)
    bar.ax.tick_params(labelsize=7)


def biology_figure(rankings: Mapping[str, pd.Series], members: Mapping[str, dict[str, set[str]]], curves: pd.DataFrame, network: pd.DataFrame,
                   signature_symbols: Sequence[str], gene_logfc: pd.DataFrame, exponent: float, seed: int, base: Path) -> list[Path]:
    """Curvas de ES (2x2 a la izquierda) y red gen-ruta con su leyenda (derecha); si no hay rutas con genes de la firma, se indica en la figura."""
    fig = plt.figure(figsize=(18, 10))
    grid = fig.add_gridspec(2, 4)
    for i in range(4):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        if i < len(curves):
            row = curves.iloc[i]
            curve_panel(ax, rankings[row["contrast"]], members[row["collection"]][row["term"]], row, signature_symbols, exponent)
        else:
            ax.axis("off")
    if len(network):
        right = grid[:, 2:].subgridspec(2, 1, height_ratios=[8, 2.2], hspace=0.05)
        ax_net = fig.add_subplot(right[0])
        norm, cmap = cnet_panel(ax_net, network, signature_symbols, gene_logfc, seed)
        slots = [fig.add_subplot(g) for g in right[1].subgridspec(1, 3, width_ratios=[1.1, 1.5, 1.4])]
        present = [c for c in CONTRAST_LABELS if c in set(network["contrast"])]
        legend_block(fig, slots, norm, cmap, present, any(g not in gene_contrasts(network) for g in signature_symbols))
    else:
        ax_net = fig.add_subplot(grid[:, 2:])
        ax_net.text(0.5, 0.5, "Ninguna ruta significativa contiene genes de la firma", ha="center", va="center")
        ax_net.axis("off")
    fig.suptitle("Interpretación biológica de la firma de Stabl: GSEA (Hallmark y GO BP) del transcriptoma de desarrollo", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return save_figure(fig, base)
