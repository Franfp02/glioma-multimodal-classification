"""Exportación de figuras y paleta apta para daltonismo compartidas por todos los módulos de visualización.

Todas las figuras se guardan en PNG a 300 ppp y en PDF vectorial con el mismo nombre base, y la figura se cierra tras
guardarla para liberar memoria en ejecuciones no interactivas (backend ``Agg``). Antes de guardar se eliminan los guiones bajos
de todo el texto visible (títulos, ejes, marcas, leyendas y anotaciones), que se sustituyen por espacios fuera de las expresiones
matemáticas ``$...$``, donde ``_`` indica un subíndice.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (ejecución sin pantalla)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

DPI: int = 300
EXTENSIONS: tuple[str, ...] = ("png", "pdf")

# Paleta Okabe-Ito, apta para daltonismo
OKABE_ITO: dict[str, str] = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "vermilion": "#D55E00",
                             "grey": "#4D4D4D", "light_grey": "#7F7F7F", "black": "#000000"}


_MATH = re.compile(r"(\$[^$]*\$)")
_TICK_PROPERTIES = ("rotation", "rotation_mode", "horizontalalignment", "verticalalignment", "fontsize", "fontstyle", "fontweight")


def strip_underscores(text: str) -> str:
    """Sustituye ``_`` por un espacio en ``text``, salvo dentro de expresiones matemáticas ``$...$`` (subíndices)."""
    return "".join(part if i % 2 else part.replace("_", " ") for i, part in enumerate(_MATH.split(text)))


def clean_figure_text(fig: plt.Figure) -> int:
    """Elimina los guiones bajos de todo el texto visible de ``fig`` (títulos, ejes, marcas, leyendas y anotaciones).

    Las marcas de los ejes se reescriben con localizadores y formateadores fijos conservando su rotación, alineación y fuente.

    Returns:
        Número de elementos de texto o ejes modificados.
    """
    fig.canvas.draw()                                            # materializa las etiquetas de marcas generadas al dibujar
    changed = 0
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            locs = axis.get_majorticklocs()
            labels = axis.get_major_formatter().format_ticks(locs)
            cleaned = [strip_underscores(label) for label in labels]
            if cleaned == list(labels):
                continue
            ticks = axis.get_ticklabels()
            props = {name: getattr(ticks[0], f"get_{name}")() for name in _TICK_PROPERTIES} if ticks else {}
            axis.set_major_locator(FixedLocator(locs))
            axis.set_ticklabels(cleaned, **props)
            changed += 1
    for text in fig.findobj(Text):
        original = text.get_text()
        cleaned = strip_underscores(original)
        if cleaned != original:
            text.set_text(cleaned)
            changed += 1
    return changed


def save_figure(fig: plt.Figure, base: Path) -> list[Path]:
    """Guarda ``fig`` como ``<base>.png`` (300 ppp) y ``<base>.pdf`` (vectorial), sin guiones bajos en el texto, y la cierra.

    Args:
        fig: Figura de matplotlib.
        base: Ruta de destino sin extensión; se crean las carpetas intermedias.

    Returns:
        Rutas de los archivos escritos, en el orden PNG y PDF.
    """
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    clean_figure_text(fig)
    paths = []
    for extension in EXTENSIONS:
        path = base.parent / f"{base.name}.{extension}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths
