"""Composición de paneles de interpretabilidad en página A4 (``\\textwidth`` de Overleaf = 175 mm -> ``figsize = (6.9, 1.85 * N)`` in).

Cada fila (4 bloques alineados): (1) H&E de la lámina con barra de escala en mm; (2) mapa de calor de la lámina completa (ov25) con el recuadro vectorial de
la ROI; (3) mapa de calor de la ROI (ov90) con barra de escala en um; (4) matriz 2 x 5 de parches extremos de la bolsa de referencia (arriba Top-5 con borde
rojo, abajo Bottom-5 con borde azul) y barra de color calibrada (``0``-``1`` en atención; ``vmin``, ``1/3`` y ``vmax`` en Grad-CAM).
Las imágenes se dibujan con ``extent`` en píxeles del lienzo original, de modo que recuadros y barras de escala son exactos aunque la imagen se haya reducido.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (servidor SSH sin pantalla)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from glioma.evaluation.figure_io import DPI, EXTENSIONS, clean_figure_text  # noqa: E402
from glioma.explainability import palettes  # noqa: E402,F401  (registra cobalt_gold para la barra de color)
from glioma.explainability.panel_data import ColorScale, PanelRow  # noqa: E402

logger = logging.getLogger(__name__)
LEFT_IN, RIGHT_IN, GAP_IN, PATCH_GAP_IN = 0.28, 0.04, 0.07, 0.02
HEADERS: tuple[str, ...] = ("H&E", "Heatmap lámina (ov25) + ROI", "Heatmap ROI (ov90)", "Top-5 / Bottom-5 (overlap 0 %)")


def nice_length(candidates: Sequence[float], max_length: float) -> float:
    """La mayor candidata ``<= max_length`` (la menor si ninguna cabe)."""
    fitting = [c for c in candidates if c <= max_length]
    return float(max(fitting) if fitting else min(candidates))


def draw_scale_bar(ax: plt.Axes, extent_w: float, extent_h: float, length_data: float, label: str, font: float) -> None:
    """Barra horizontal (unidades de datos) abajo a la izquierda con etiqueta blanca con contorno negro."""
    x0, y = 0.05 * extent_w, 0.93 * extent_h
    halo = [patheffects.withStroke(linewidth=1.6, foreground="black")]
    ax.plot([x0, x0 + length_data], [y, y], color="white", lw=1.4, solid_capstyle="butt", path_effects=halo)
    ax.text(x0 + length_data / 2, y - 0.015 * extent_h, label, color="white", fontsize=font, ha="center", va="bottom", path_effects=halo)


def _image_axes(fig: plt.Figure, rect: tuple[float, float, float, float], image: np.ndarray, extent: tuple[float, float]) -> plt.Axes:
    """Eje sin marcos con ``image`` en ``extent = (ancho, alto)`` de datos (origen arriba a la izquierda)."""
    ax = fig.add_axes(rect)
    ax.imshow(image, extent=(0, extent[0], extent[1], 0), interpolation="lanczos", aspect="equal")
    ax.set_xlim(0, extent[0])
    ax.set_ylim(extent[1], 0)
    ax.axis("off")
    return ax


def _patch_axes(fig: plt.Figure, rect: tuple[float, float, float, float], image: np.ndarray, color: str, linewidth: float) -> None:
    """Parche con borde fino de color (los *spines* sustituyen a ``axis('off')``)."""
    ax = fig.add_axes(rect)
    ax.imshow(image, interpolation="lanczos")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(linewidth)


def _colorbar(fig: plt.Figure, rect: tuple[float, float, float, float], scale: ColorScale, font: float) -> None:
    """Barra de color horizontal con marcas calibradas según el tipo de mapa."""
    cax = fig.add_axes(rect)
    if scale.kind == "attention":
        norm, ticks, labels, title = Normalize(0.0, 1.0), [0.0, 0.5, 1.0], ["0", "0.5", "1"], "Atención (cuantil ECDF global)"
    else:
        norm = TwoSlopeNorm(vcenter=scale.vcenter, vmin=scale.vmin, vmax=scale.vmax)
        ticks, labels, title = [scale.vmin, scale.vcenter, scale.vmax], [f"{scale.vmin:.4f}", "1/3", f"{scale.vmax:.4f}"], "Grad-CAM p (neutro 1/3)"
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=scale.cmap), cax=cax, orientation="horizontal", ticks=ticks)
    bar.ax.set_xticklabels(labels, fontsize=font * 0.9)
    bar.ax.tick_params(length=1.5, width=0.4, pad=1)
    bar.outline.set_linewidth(0.4)
    cax.set_title(title, fontsize=font * 0.9, pad=1.5)


def _row_geometry(cfg: dict[str, Any]) -> dict[str, float]:
    """Medidas (in) de las columnas: tres cuadrados iguales y la matriz de parches con su ancho fijo."""
    p = cfg["panel"]
    patch, k = float(p["patch_in"]), int(p["top_k"])
    grid_w = k * patch + (k - 1) * PATCH_GAP_IN
    square = (float(p["figure_width_in"]) - LEFT_IN - RIGHT_IN - grid_w - 3 * GAP_IN) / 3
    if square <= 0.3:
        raise ValueError(f"No cabe el panel: lado de columna {square:.2f} in; reduce panel.patch_in o top_k")
    return {"square": square, "grid_w": grid_w, "patch": patch, "k": k}


def compose_panel(rows: Sequence[PanelRow], cfg: dict[str, Any]) -> plt.Figure:
    """Figura de ``len(rows)`` filas con ``figsize = (figure_width_in, row_height_in * N)``.

    Raises:
        ValueError: Si no hay filas o el diseño no cabe en el ancho.
    """
    if not rows:
        raise ValueError("Se necesita al menos una fila")
    p, g = cfg["panel"], _row_geometry(cfg)
    width, row_h, font = float(p["figure_width_in"]), float(p["row_height_in"]), float(p["font_size"])
    height = row_h * len(rows)
    fig = plt.figure(figsize=(width, height), dpi=DPI)
    fx, fy = (lambda v: v / width), (lambda v: v / height)
    square, patch = g["square"], g["patch"]
    x_cols = [LEFT_IN + i * (square + GAP_IN) for i in range(3)]
    x_grid = x_cols[2] + square + GAP_IN
    block_h = 2 * patch + PATCH_GAP_IN + 0.12 + 0.07 + 0.10
    for r, row in enumerate(rows):
        top = height - r * row_h                                        # borde superior de la fila (in)
        y_sq = top - (row_h - square) / 2 - square
        rect = lambda x, y, w, h: (fx(x), fy(y), fx(w), fy(h))        # noqa: E731
        w_c, h_c = row.canvas_size
        ax1 = _image_axes(fig, rect(x_cols[0], y_sq, square, square), row.wsi_he, (w_c, h_c))
        mm = nice_length(p["scale_bar_mm"], 0.3 * w_c * row.downsample[0] * row.mpp_nat / 1000)
        draw_scale_bar(ax1, w_c, h_c, mm * 1000 / (row.mpp_nat * row.downsample[0]), f"{mm:g} mm", font)
        ax2 = _image_axes(fig, rect(x_cols[1], y_sq, square, square), row.wsi_heat, (w_c, h_c))
        x1, y1, x2, y2 = row.roi_bbox
        box, box_cfg = ((x1 / row.downsample[0], y1 / row.downsample[1]), (x2 - x1) / row.downsample[0], (y2 - y1) / row.downsample[1]), cfg["heatmap"]["roi_box"]
        for color, lw in ((box_cfg["outer_color"], p["roi_box_outer_lw"]), (box_cfg["inner_color"], p["roi_box_inner_lw"])):
            ax2.add_patch(Rectangle(box[0], box[1], box[2], fill=False, edgecolor=color, linewidth=float(lw), joinstyle="miter"))    # doble borde concéntrico
        rw, rh = x2 - x1, y2 - y1
        ax3 = _image_axes(fig, rect(x_cols[2], y_sq, square, square), row.roi_heat, (rw, rh))
        um = nice_length(p["scale_bar_um"], 0.3 * rw * row.mpp_nat)
        draw_scale_bar(ax3, rw, rh, um / row.mpp_nat, f"{um:g} µm", font)
        fig.text(fx(0.03), fy(top - row_h / 2), "\n".join(row.label), rotation=90, ha="left", va="center", fontsize=font, linespacing=1.15)
        y_block_top = top - (row_h - block_h) / 2
        for r_i, (images, color) in enumerate(((row.top, p["top_color"]), (row.bottom, p["bottom_color"]))):
            y = y_block_top - (r_i + 1) * patch - r_i * PATCH_GAP_IN
            for c_i, image in enumerate(images):
                _patch_axes(fig, rect(x_grid + c_i * (patch + PATCH_GAP_IN), y, patch, patch), image, color, float(p["patch_border_linewidth"]))
        _colorbar(fig, rect(x_grid + 0.1 * g["grid_w"], y_block_top - 2 * patch - PATCH_GAP_IN - 0.12 - 0.07, 0.8 * g["grid_w"], 0.07), row.scale, font)
        if r == 0:
            for x, text in zip(x_cols + [x_grid], HEADERS):
                fig.text(fx(x + (square if x != x_grid else g["grid_w"]) / 2), fy(top - 0.09), text, fontsize=font, ha="center", va="center", weight="bold")
    return fig


def save_panel(fig: plt.Figure, base: Path) -> list[Path]:
    """Guarda ``<base>.png`` (300 dpi) y ``<base>.pdf`` (vectorial) conservando EXACTAMENTE el ``figsize`` (sin ``bbox_inches='tight'``) y cierra la figura."""
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    clean_figure_text(fig)
    paths = []
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        for extension in EXTENSIONS:
            path = base.parent / f"{base.name}.{extension}"
            fig.savefig(path, dpi=DPI)
            paths.append(path)
    plt.close(fig)
    return paths
