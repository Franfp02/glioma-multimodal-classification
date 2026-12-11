"""Lienzo 2D de una región del nivel 0 y acumulación de puntuaciones por parche (``score_sum`` y ``patch_count``).

* **WSI:** lienzo = miniatura de lado mayor ``~2048`` px con escalas exactas ``s_x = W0 / W_C`` y ``s_y = H0 / H_C``.
* **ROI:** lienzo = recorte nativo del nivel 0 (escala 1:1).

Cada parche suma su escalar en el bloque proyectado ``[floor(x / s_x), ceil((x + P0) / s_x))`` y el promedio es
``score_sum / max(patch_count, 1)`` (promedio píxel a píxel donde los parches se solapan).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from glioma.explainability.slide_io import Bbox, overview_size

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CanvasSpec:
    """Lienzo de ``region`` (nivel 0) de ``width x height`` px con escalas ``(s_x, s_y)`` = píxeles de nivel 0 por píxel de lienzo."""

    region: Bbox
    width: int
    height: int
    s_x: float
    s_y: float

    @classmethod
    def for_wsi(cls, dimensions: tuple[int, int], max_side: int) -> "CanvasSpec":
        """Lienzo de toda la lámina con lado mayor ``max_side`` y escalas exactas ``W0 / W_C``, ``H0 / H_C``."""
        width_c, height_c = overview_size(dimensions, max_side)
        return cls((0, 0, dimensions[0], dimensions[1]), width_c, height_c, dimensions[0] / width_c, dimensions[1] / height_c)

    @classmethod
    def for_roi(cls, region: Sequence[int]) -> "CanvasSpec":
        """Lienzo del ROI en escala 1:1 con el nivel 0."""
        x1, y1, x2, y2 = (int(v) for v in region)
        return cls((x1, y1, x2, y2), x2 - x1, y2 - y1, 1.0, 1.0)

    @property
    def downsample(self) -> np.ndarray:
        """``[s_x, s_y]`` (``float64``)."""
        return np.array([self.s_x, self.s_y], dtype=np.float64)

    def blocks(self, coords: np.ndarray, patch_level0: int) -> np.ndarray:
        """Bloques ``[x1, x2, y1, y2]`` (columnas de lienzo) de cada parche: ``floor`` / ``ceil`` recortados al lienzo, int64 ``[M, 4]``."""
        x = (np.asarray(coords, dtype=np.float64)[:, 0] - self.region[0])
        y = (np.asarray(coords, dtype=np.float64)[:, 1] - self.region[1])
        x1, x2 = np.floor(x / self.s_x), np.ceil((x + patch_level0) / self.s_x)
        y1, y2 = np.floor(y / self.s_y), np.ceil((y + patch_level0) / self.s_y)
        return np.stack([np.clip(x1, 0, self.width), np.clip(x2, 0, self.width), np.clip(y1, 0, self.height), np.clip(y2, 0, self.height)],
                        axis=1).astype(np.int64)


def accumulate(spec: CanvasSpec, coords: np.ndarray, values: np.ndarray, patch_level0: int) -> tuple[np.ndarray, np.ndarray]:
    """``(score_sum [n, H, W] float32, patch_count [H, W] uint16)``: suma de los ``n`` escalares de cada parche en su bloque.

    Args:
        spec: Lienzo destino.
        coords: Esquinas ``(x, y)`` del nivel 0, ``[M, 2]``.
        values: ``[M, n]`` (``n`` mapas a la vez, p. ej. ``q`` y ``p^c``) con valores finitos.
        patch_level0: Lado ``P0`` del parche en el nivel 0.

    Raises:
        ValueError: Si las formas son incoherentes o hay valores no finitos.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != len(coords):
        raise ValueError(f"values {values.shape} incoherente con {len(coords)} parches")
    if not np.isfinite(values).all():
        raise ValueError("Hay puntuaciones no finitas (NaN/Inf) en los parches")
    total = np.zeros((values.shape[1], spec.height, spec.width), dtype=np.float32)
    count = np.zeros((spec.height, spec.width), dtype=np.uint16)
    for (x1, x2, y1, y2), row in zip(spec.blocks(coords, patch_level0), values):
        if x2 > x1 and y2 > y1:
            total[:, y1:y2, x1:x2] += row[:, None, None]
            count[y1:y2, x1:x2] += 1
    logger.info("Lienzo %dx%d (s=%.3f, %.3f): %d parches, solape máximo %d, cobertura %.1f %%", spec.width, spec.height, spec.s_x, spec.s_y,
                len(coords), int(count.max()), 100 * float((count > 0).mean()))
    return total, count


def average(total: np.ndarray, count: np.ndarray) -> np.ndarray:
    """Promedio ``score_sum / max(patch_count, 1)`` calculado en el sitio sobre ``total`` (devuelve el mismo array)."""
    np.divide(total, np.maximum(count, 1).astype(np.float32)[None], out=total)
    return total
