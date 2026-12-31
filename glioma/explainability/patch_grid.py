"""Rejilla de parches solapados sobre una región del nivel 0 y filtrado por fracción de tejido HEST.

Convención de solapamiento (FRACCIÓN de ``P0``, no píxeles de Trident): paso ``S = (1 - overlap) * P0`` redondeado a entero.
``--mode wsi`` usa ``overlap = 0.25`` (``S = 0.75 P0``) y ``--mode roi`` ``overlap = 0.90`` (``S = 0.10 P0``).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

from glioma.explainability.tissue_mask import TissueIndex

logger = logging.getLogger(__name__)


def stride_for(patch_level0: int, overlap: float) -> int:
    """Paso en píxeles del nivel 0: ``max(1, round((1 - overlap) * P0))``.

    Raises:
        ValueError: Si ``overlap`` no está en ``[0, 1)`` o ``P0 < 1``.
    """
    if not 0.0 <= overlap < 1.0 or patch_level0 < 1:
        raise ValueError(f"overlap={overlap} debe estar en [0, 1) y P0={patch_level0} >= 1")
    return max(1, round((1.0 - overlap) * patch_level0))


def _axis(start: int, stop: int, patch_level0: int, stride: int) -> np.ndarray:
    """Posiciones de la esquina del parche en un eje: ``start, start+S, ...`` y siempre la última ``stop - P0`` (cobertura total)."""
    last = stop - patch_level0
    positions = np.arange(start, last + 1, stride, dtype=np.int64)
    return positions if positions[-1] == last else np.append(positions, last)


def grid_coords(region: Sequence[int], patch_level0: int, stride: int) -> np.ndarray:
    """Esquinas ``(x, y)`` (int64 ``[M, 2]``, orden por filas) de los parches que caben ENTEROS en ``region`` (nivel 0).

    Raises:
        ValueError: Si la región es menor que un parche.
    """
    x1, y1, x2, y2 = (int(v) for v in region)
    if x2 - x1 < patch_level0 or y2 - y1 < patch_level0:
        raise ValueError(f"La región {[x1, y1, x2, y2]} es menor que un parche de {patch_level0} px")
    xs, ys = _axis(x1, x2, patch_level0, stride), _axis(y1, y2, patch_level0, stride)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)


def filter_by_tissue(coords: np.ndarray, tissue: TissueIndex, patch_level0: int, min_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Parches con al menos ``min_fraction`` de tejido: ``(coords filtradas, fracciones)``.

    Raises:
        ValueError: Si ``min_fraction`` no está en ``(0, 1]`` o ningún parche supera el umbral.
    """
    if not 0.0 < min_fraction <= 1.0:
        raise ValueError(f"min_fraction={min_fraction} debe estar en (0, 1]")
    fractions = tissue.fractions(coords, patch_level0)
    keep = fractions >= min_fraction
    if not keep.any():
        raise ValueError(f"Ningún parche de {len(coords)} alcanza {min_fraction:.0%} de tejido: región sin tejido HEST")
    logger.info("Filtro de tejido (>= %.0f %%): %d / %d parches (%.1f %%)", 100 * min_fraction, int(keep.sum()), len(coords), 100 * keep.mean())
    return coords[keep], fractions[keep]
