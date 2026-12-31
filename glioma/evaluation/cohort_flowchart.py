"""Flujo de selección de la cohorte (CONSORT), trazado con matplotlib (backend Agg)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: sin ventanas (se ejecuta en un servidor)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from glioma.evaluation.figure_io import OKABE_ITO, save_figure  # noqa: E402

BLUE, ORANGE, GREEN, VERMILLION, GREY = (OKABE_ITO[k] for k in ("blue", "orange", "green", "vermilion", "grey"))


def _box(ax: plt.Axes, xy: tuple[float, float], size: tuple[float, float], text: str, color: str) -> None:
    x, y = xy
    w, h = size
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                linewidth=1.8, edgecolor=color, facecolor=color + "26"))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, color="black", linespacing=1.35)


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 1.5})


def plot_attrition_flowchart(counts: dict[str, int], project_counts: dict[str, int],
                             split_class_counts: dict[str, dict[str, int]], out_png: Path) -> list[Path]:
    """Dibuja el decaimiento de la cohorte y lo guarda en PNG (300 DPI) y PDF vectorial.

    Args:
        counts: Salida de ``compute_attrition``.
        project_counts: Pacientes iniciales por proyecto (``TCGA-LGG``, ``TCGA-GBM``).
        split_class_counts: ``{'train': {clase: n}, 'test': {clase: n}}``.
        out_png: Ruta del PNG; el PDF se escribe junto a él.

    Returns:
        Rutas de los ficheros generados.
    """
    n0, nf = counts["n_inicial"], counts["n_multimodal_final"]
    pct = lambda n: f"{100 * n / n0:.1f}%"  # noqa: E731
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    projects = " | ".join(f"{k}: {v}" for k, v in project_counts.items())
    _box(ax, (0.5, 0.91), (0.56, 0.11), f"Cohorte inicial (pacientes únicos)\nN = {n0}\n{projects}", BLUE)
    criteria = [
        (0.17, "Clase molecular válida", counts["n_clase"], ORANGE),
        (0.50, "RNA-Seq primario (01) >= 1", counts["n_rna"], GREEN),
        (0.83, "WSI diagnóstica primaria (01) >= 1", counts["n_wsi"], VERMILLION),
    ]
    for x, label, n, color in criteria:
        _arrow(ax, (0.5, 0.855), (x, 0.745))
        _box(ax, (x, 0.69), (0.29, 0.105),
             f"{label}\nN = {n} ({pct(n)})\nDescartados: {n0 - n} ({pct(n0 - n)})", color)
        _arrow(ax, (x, 0.635), (0.5, 0.535))
    _box(ax, (0.5, 0.48), (0.62, 0.105),
         f"Intersección de los 3 criterios\nN_multimodal_final = {nf} ({pct(nf)})\n"
         f"Descartados por >= 1 criterio: {n0 - nf} ({pct(n0 - nf)})", BLUE)

    for x, split, color in ((0.27, "train", GREEN), (0.73, "test", ORANGE)):
        classes = split_class_counts[split]
        n = sum(classes.values())
        title = "Desarrollo interno (train, 80%)" if split == "train" else "Conjunto de prueba independiente (20%)"
        detail = "\n".join(f"{c}: {v}" for c, v in classes.items())
        _arrow(ax, (0.5, 0.425), (x, 0.31))
        _box(ax, (x, 0.19), (0.40, 0.23), f"{title}\nN = {n} ({100 * n / nf:.1f}% de la cohorte final)\n{detail}", color)

    fig.suptitle("Diagrama de selección de la cohorte multimodal TCGA-LGG + TCGA-GBM", fontsize=14,
                 fontweight="bold")
    return save_figure(fig, out_png.with_suffix(""))
