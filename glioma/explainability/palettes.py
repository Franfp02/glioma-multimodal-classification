"""Paletas de los mapas de calor de explicabilidad: ``viridis`` (atención) y ``cobalt_gold`` divergente centrada en ``1/C`` (Grad-CAM).

* **Atención** (cuantil ECDF ``q`` en ``[0, 1]``): ``viridis``, perceptualmente uniforme y apta para daltonismo.
* **Grad-CAM** (``p`` con neutro ``1/C``): ``cobalt_gold`` (``LinearSegmentedColormap`` registrada en matplotlib al importar este módulo) con
  ``TwoSlopeNorm(vmin, 1/C, vmax)``. Paradas exactas: ``0.0`` ``#0369A1`` (azul cobalto, ``p < 1/C`` máximo en contra), ``0.25`` ``#38BDF8`` (azul cielo),
  ``0.5`` ``#FFFFFF`` (blanco puro, ``p = 1/C``), ``0.75`` ``#FACC15`` (amarillo oro) y ``1.0`` ``#D97706`` (ámbar intenso, ``p > 1/C`` máximo a favor). Sin rojos,
  violetas ni marrones, de modo que no se confunde con la eosina ni la hematoxilina.

Los nombres de los mapas de color se definen en ``config_wsi.yaml -> explainability.heatmap`` (``attention_cmap`` y ``gradcam.cmap``) y las barras de color de
``09e`` leen esos mismos nombres, de modo que mapa y barra usan EXACTAMENTE la misma paleta. Las funciones devuelven RGB ``float32`` en ``[0, 255]``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (servidor SSH sin pantalla)
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ATTENTION_CMAP: str = "viridis"
GRADCAM_CMAP: str = "cobalt_gold"
COBALT_GOLD_STOPS: tuple[tuple[float, str], ...] = ((0.0, "#0369A1"), (0.25, "#38BDF8"), (0.5, "#FFFFFF"), (0.75, "#FACC15"), (1.0, "#D97706"))


def register_colormaps() -> None:
    """Registra (con ``N = 257`` el neutro 0.5 y las paradas 0.25 / 0.75 caen EXACTAMENTE en una muestra: ``#FFFFFF`` puro en ``1/C``) ``cobalt_gold`` en matplotlib (idempotente: sustituye el registro previo con las mismas paradas)."""
    matplotlib.colormaps.register(LinearSegmentedColormap.from_list(GRADCAM_CMAP, list(COBALT_GOLD_STOPS), N=257), name=GRADCAM_CMAP, force=True)


register_colormaps()


def colormap_rgb(position: np.ndarray, cmap: str) -> np.ndarray:
    """RGB ``float32`` ``[..., 3]`` en ``[0, 255]`` de ``position`` ``[...]`` en ``[0, 1]`` (se recorta) con el mapa ``cmap`` de matplotlib."""
    rgba = matplotlib.colormaps[cmap](np.clip(np.asarray(position, dtype=np.float64), 0.0, 1.0))
    return (np.asarray(rgba)[..., :3] * 255.0).astype(np.float32)


def attention_rgb(q: np.ndarray, cmap: str = ATTENTION_CMAP) -> np.ndarray:
    """Color de atención de ``q`` ``[...]`` en ``[0, 1]``."""
    return colormap_rgb(q, cmap)


def gradcam_rgb(t: np.ndarray, cmap: str = GRADCAM_CMAP) -> np.ndarray:
    """Color Grad-CAM de la posición normalizada ``t`` ``[...]`` (``TwoSlopeNorm``: el neutro ``1/C`` cae en ``t = 0.5``)."""
    return colormap_rgb(t, cmap)
