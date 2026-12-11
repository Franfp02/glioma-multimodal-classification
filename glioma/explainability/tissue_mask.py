"""Máscara de tejido de HEST (contornos de Trident) rasterizada con ``cv2.fillPoly`` y fracción de tejido por parche con ``cv2.integral``.

El ``.geojson`` de Trident guarda los polígonos en píxeles del NIVEL 0 (aunque declare EPSG:3857). Los anillos exteriores se rellenan con 1 y
los agujeros interiores con 0, sobre una máscara submuestreada ``ds`` veces. Con la imagen integral la fracción de tejido de cualquier
conjunto de parches se obtiene vectorizada, sin rasterizar parche a parche.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _rings(geometry: dict[str, Any]) -> list[list[np.ndarray]]:
    """Polígonos del ``geometry`` GeoJSON como listas ``[exterior, hueco, ...]`` de arrays ``[N, 2]``.

    Raises:
        ValueError: Si el tipo de geometría no es ``Polygon`` ni ``MultiPolygon``.
    """
    kind = geometry.get("type")
    if kind == "Polygon":
        polygons = [geometry["coordinates"]]
    elif kind == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        raise ValueError(f"Geometría '{kind}' no soportada (solo Polygon y MultiPolygon)")
    return [[_normalize_y(np.asarray(ring, dtype=np.float64)[:, :2]) for ring in polygon] for polygon in polygons]


def _normalize_y(ring: np.ndarray) -> np.ndarray:
    """Anillo con la coordenada ``Y`` en positivo: ``y_level0 = -y`` cuando ``Y <= 0`` (algunos contornos HEST/Trident la traen negada)."""
    out = ring.copy()
    out[:, 1] = np.where(out[:, 1] <= 0.0, -out[:, 1], out[:, 1])
    return out


def rasterize_geojson(path: Path, dimensions: tuple[int, int], ds: int) -> tuple[np.ndarray, int]:
    """Máscara binaria ``uint8 [ceil(H/ds), ceil(W/ds)]`` del tejido (exterior = 1, agujeros = 0) y nº de agujeros dibujados.

    Args:
        path: ``<batch>/contours_geojson/<slide_id>.geojson``.
        dimensions: ``(W0, H0)`` del nivel 0.
        ds: Factor de submuestreo de la máscara (> 0).

    Raises:
        FileNotFoundError: Si falta el ``.geojson``.
        ValueError: Si ``ds < 1`` o el archivo no tiene polígonos.
    """
    if ds < 1:
        raise ValueError(f"ds={ds} inválido")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Falta el contorno HEST {path}")
    features = json.loads(path.read_text(encoding="utf-8")).get("features", [])
    width, height = dimensions
    mask = np.zeros((-(-height // ds), -(-width // ds)), dtype=np.uint8)
    n_polygons = n_holes = 0
    for feature in features:
        for polygon in _rings(feature["geometry"]):
            n_polygons += 1
            for index, ring in enumerate(polygon):
                points = np.round(ring / ds).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [points], 1 if index == 0 else 0)
                n_holes += index > 0
    if n_polygons == 0:
        raise ValueError(f"{path.name} no contiene polígonos de tejido")
    logger.info("%s: %d polígonos, %d agujeros, tejido %.1f %% de la máscara (ds=%d)", path.name, n_polygons, n_holes, 100 * mask.mean(), ds)
    return mask, n_holes


def tissue_min_side(path: Path) -> int:
    """Lado MENOR (px del nivel 0) de la caja envolvente del tejido segmentado (anillos exteriores del ``.geojson`` HEST, con ``Y`` normalizada).

    Raises:
        FileNotFoundError: Si falta el ``.geojson``.
        ValueError: Si el archivo no tiene polígonos.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Falta el contorno HEST {path}")
    exteriors = [polygon[0] for feature in json.loads(path.read_text(encoding="utf-8")).get("features", []) for polygon in _rings(feature["geometry"])]
    if not exteriors:
        raise ValueError(f"{path.name} no contiene polígonos de tejido")
    points = np.concatenate(exteriors)
    return int(np.floor(min(points[:, 0].max() - points[:, 0].min(), points[:, 1].max() - points[:, 1].min())))


def canvas_tissue_mask(path: Path, region: Sequence[int], width: int, height: int, s_x: float, s_y: float) -> np.ndarray:
    """Máscara booleana ``[height, width]`` del tejido del ``.geojson`` HEST en un lienzo de ``region`` (nivel 0) con escalas ``(s_x, s_y)``.

    Cada polígono se rasteriza en un búfer local (su caja recortada al lienzo): anillo exterior (``coordinates[0]``) = 1 y anillos interiores
    (``coordinates[1:]``, huecos y fisuras) = 0, y se combina con OR; así un agujero no borra a otros polígonos y se recorta a la ventana del ROI.

    Raises:
        FileNotFoundError: Si falta el ``.geojson``.
        ValueError: Si el lienzo o las escalas no son positivos.
    """
    if width < 1 or height < 1 or s_x <= 0 or s_y <= 0:
        raise ValueError(f"Lienzo {width}x{height} o escalas ({s_x}, {s_y}) inválidos")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Falta el contorno HEST {path}")
    x0, y0 = float(region[0]), float(region[1])
    mask = np.zeros((height, width), dtype=np.uint8)
    for feature in json.loads(path.read_text(encoding="utf-8")).get("features", []):
        for polygon in _rings(feature["geometry"]):
            rings = [np.column_stack([(r[:, 0] - x0) / s_x, (r[:, 1] - y0) / s_y]) for r in polygon]
            left, top = max(int(np.floor(rings[0][:, 0].min())), 0), max(int(np.floor(rings[0][:, 1].min())), 0)
            right, bottom = min(int(np.ceil(rings[0][:, 0].max())) + 1, width), min(int(np.ceil(rings[0][:, 1].max())) + 1, height)
            if right <= left or bottom <= top:
                continue                                                          # polígono fuera de la ventana
            local = np.zeros((bottom - top, right - left), dtype=np.uint8)
            for index, ring in enumerate(rings):
                points = np.round(ring - [left, top]).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(local, [points], 1 if index == 0 else 0)
            mask[top:bottom, left:right] |= local
    return mask.astype(bool)


@dataclass(frozen=True)
class TissueIndex:
    """Máscara de tejido submuestreada y su imagen integral ``(H'+1, W'+1)`` para sumas rectangulares O(1)."""

    mask: np.ndarray
    integral: np.ndarray
    ds: int

    @classmethod
    def from_geojson(cls, path: Path, dimensions: tuple[int, int], ds: int) -> "TissueIndex":
        """Rasteriza el ``.geojson`` y calcula la imagen integral (``cv2.integral``)."""
        mask, _ = rasterize_geojson(path, dimensions, ds)
        return cls(mask, cv2.integral(mask, sdepth=cv2.CV_64F), ds)

    def fractions(self, coords: np.ndarray, patch_level0: int) -> np.ndarray:
        """Fracción de píxeles de tejido ``[0, 1]`` de cada parche ``[x, x + P0) x [y, y + P0)`` (nivel 0), vectorizada.

        El parche se proyecta a la máscara con ``floor`` / ``ceil`` (error de borde menor que un píxel de máscara).
        """
        coords = np.asarray(coords, dtype=np.int64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"coords debe ser [M, 2], no {coords.shape}")
        rows, cols = self.mask.shape
        x1 = np.clip(coords[:, 0] // self.ds, 0, cols)
        y1 = np.clip(coords[:, 1] // self.ds, 0, rows)
        x2 = np.clip(-(-(coords[:, 0] + patch_level0) // self.ds), 0, cols)
        y2 = np.clip(-(-(coords[:, 1] + patch_level0) // self.ds), 0, rows)
        area = np.maximum((x2 - x1) * (y2 - y1), 1)
        total = self.integral[y2, x2] - self.integral[y1, x2] - self.integral[y2, x1] + self.integral[y1, x1]
        return (total / area).astype(np.float32)
