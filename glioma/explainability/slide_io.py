"""Lectura de láminas (OpenSlide) y geometría física de los parches según el MPP nativo.

Todas las coordenadas son del NIVEL 0 (resolución máxima nativa). :class:`SlideReader` es el contrato mínimo que usan el extractor y el
renderizador de mapas; :class:`OpenSlideReader` lo implementa para los ``.svs`` de TCGA y :class:`ArraySlideReader` para pruebas sintéticas.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)
Bbox = tuple[int, int, int, int]
MPP_KEYS: tuple[str, str] = ("openslide.mpp-x", "openslide.mpp-y")


class SlideReader(Protocol):
    """Contrato de lectura: dimensiones y MPP del nivel 0, recortes RGB del nivel 0 y miniatura con escala exacta."""

    dimensions: tuple[int, int]
    mpp: Optional[float]

    def read_region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        """Recorte RGB ``uint8 [height, width, 3]`` del nivel 0 con esquina superior izquierda ``(x, y)``."""

    def read_overview(self, max_side: int) -> tuple[np.ndarray, tuple[float, float]]:
        """Miniatura RGB de lado mayor ``max_side`` y escalas exactas ``(s_x, s_y) = (W0 / W_C, H0 / H_C)``."""

    def close(self) -> None:
        """Libera el *handle* de la lámina."""


def validate_bbox(bbox: Sequence[int], dimensions: tuple[int, int]) -> Bbox:
    """Comprueba ``0 <= x1 < x2 <= W`` y ``0 <= y1 < y2 <= H`` (nivel 0) y devuelve la tupla de enteros.

    Raises:
        ValueError: Si no son 4 enteros o la región es vacía o sale de la lámina.
    """
    if len(bbox) != 4:
        raise ValueError(f"La región debe ser [x1, y1, x2, y2], no {list(bbox)}")
    x1, y1, x2, y2 = (int(v) for v in bbox)
    width, height = dimensions
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Región {[x1, y1, x2, y2]} inválida para un nivel 0 de {width} x {height} px")
    return x1, y1, x2, y2


def overview_size(dimensions: tuple[int, int], max_side: int) -> tuple[int, int]:
    """``(W_C, H_C)`` de la miniatura de lado mayor ``max_side`` (nunca amplía por encima del nivel 0)."""
    width, height = dimensions
    factor = min(1.0, max_side / max(width, height))
    return max(1, round(width * factor)), max(1, round(height * factor))


class OpenSlideReader:
    """``SlideReader`` sobre ``openslide`` (``.svs`` de TCGA). El *handle* se abre en el constructor (crear uno por proceso/worker)."""

    def __init__(self, path: Path) -> None:
        import openslide

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"No existe la lámina {self.path}")
        self._slide = openslide.OpenSlide(str(self.path))
        self.dimensions: tuple[int, int] = tuple(int(v) for v in self._slide.dimensions)
        self.mpp: Optional[float] = _native_mpp(self._slide.properties)

    def read_region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        validate_bbox((x, y, x + width, y + height), self.dimensions)
        return np.asarray(self._slide.read_region((int(x), int(y)), 0, (int(width), int(height))).convert("RGB"))

    def read_overview(self, max_side: int) -> tuple[np.ndarray, tuple[float, float]]:
        from PIL import Image

        width0, height0 = self.dimensions
        width_c, height_c = overview_size(self.dimensions, max_side)
        level = self._slide.get_best_level_for_downsample(max(width0 / width_c, 1.0))
        image = self._slide.read_region((0, 0), level, self._slide.level_dimensions[level]).convert("RGB")
        if image.size != (width_c, height_c):
            image = image.resize((width_c, height_c), Image.LANCZOS)
        return np.asarray(image), (width0 / width_c, height0 / height_c)

    def close(self) -> None:
        self._slide.close()


def _native_mpp(properties: Any) -> Optional[float]:
    """MPP nativo (``openslide.mpp-x``); avisa si ``mpp-y`` difiere más de un 5 %. ``None`` si la lámina no lo declara."""
    raw_x = properties.get(MPP_KEYS[0])
    if raw_x is None:
        return None
    mpp_x = float(raw_x)
    raw_y = properties.get(MPP_KEYS[1])
    if raw_y is not None and abs(float(raw_y) - mpp_x) / mpp_x > 0.05:
        logger.warning("mpp-x=%s y mpp-y=%s difieren más de un 5 %%; se usa mpp-x", raw_x, raw_y)
    return mpp_x


class ArraySlideReader:
    """``SlideReader`` sobre una matriz RGB en memoria (nivel 0 = la matriz); solo para pruebas sintéticas."""

    def __init__(self, image: np.ndarray, mpp: Optional[float] = 0.5) -> None:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(f"Se espera RGB uint8 [H, W, 3], no {image.dtype}{image.shape}")
        self._image = image
        self.dimensions = (int(image.shape[1]), int(image.shape[0]))
        self.mpp = mpp

    def read_region(self, x: int, y: int, width: int, height: int) -> np.ndarray:
        validate_bbox((x, y, x + width, y + height), self.dimensions)
        return self._image[y:y + height, x:x + width].copy()

    def read_overview(self, max_side: int) -> tuple[np.ndarray, tuple[float, float]]:
        width0, height0 = self.dimensions
        width_c, height_c = overview_size(self.dimensions, max_side)
        small = cv2.resize(self._image, (width_c, height_c), interpolation=cv2.INTER_AREA) if (width_c, height_c) != (width0, height0) else self._image
        return small.copy(), (width0 / width_c, height0 / height_c)

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class PatchGeometry:
    """Geometría física de un parche de 20x: magnificación nativa, ``P0`` (px del nivel 0), entrada del codificador y ROI por defecto."""

    magnification: int
    mpp_nat: float
    patch_level0: int
    input_px: int
    roi_default_level0: int

    @property
    def needs_resize(self) -> bool:
        """``True`` si el recorte de nivel 0 hay que reducirlo a ``input_px`` (láminas de 40x)."""
        return self.patch_level0 != self.input_px


def patch_geometry(mpp_nat: Optional[float], geometry_cfg: dict[str, Any], input_px: int) -> PatchGeometry:
    """Geometría según el MPP nativo: ``< mpp_40x_max`` -> 40x (P0=448); ``[mpp_40x_max, mpp_20x_max)`` -> 20x (P0=224).

    Raises:
        ValueError: Si la lámina no declara MPP, su MPP no alcanza 20x (``>= mpp_20x_max``) o P0 no coincide con el tamaño de entrada
            en 20x (el recorte de 20x no se remuestrea).
    """
    if mpp_nat is None or mpp_nat <= 0:
        raise ValueError("La lámina no declara 'openslide.mpp-x': no se puede fijar la escala física")
    lo, hi = float(geometry_cfg["mpp_40x_max"]), float(geometry_cfg["mpp_20x_max"])
    if mpp_nat >= hi:
        raise ValueError(f"MPP nativo {mpp_nat:.4f} >= {hi}: la lámina no alcanza 20x")
    key, magnification = ("x40", 40) if mpp_nat < lo else ("x20", 20)
    p0 = int(geometry_cfg["patch_level0"][key])
    if magnification == 20 and p0 != input_px:
        raise ValueError(f"En 20x P0 ({p0}) debe coincidir con la entrada del codificador ({input_px}): no se remuestrea")
    return PatchGeometry(magnification, float(mpp_nat), p0, int(input_px), int(round(float(geometry_cfg["roi_default_um"]) / float(mpp_nat))))


def default_roi(center: Sequence[float], side_level0: int, dimensions: tuple[int, int]) -> Bbox:
    """ROI cuadrada de lado ``side_level0`` centrada en ``center`` (nivel 0) desplazada para quedar dentro de la lámina.

    Raises:
        ValueError: Si la lámina es menor que el ROI.
    """
    width, height = dimensions
    if side_level0 > min(width, height):
        raise ValueError(f"El ROI por defecto ({side_level0} px) excede la lámina ({width} x {height})")
    x1 = int(np.clip(round(center[0] - side_level0 / 2), 0, width - side_level0))
    y1 = int(np.clip(round(center[1] - side_level0 / 2), 0, height - side_level0))
    return x1, y1, x1 + side_level0, y1 + side_level0
