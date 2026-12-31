"""Registro de ROI por lámina (``results/explainability/selected_rois.csv``): una única fila por ``slide_id``.

Columnas: ``slide_id, mpp_nat, x0_roi, y0_roi, roi_width_0, roi_height_0`` (esquina superior izquierda y tamaño en píxeles del NIVEL 0).
El lado es FÍSICO, ``geometry.roi_default_um`` (672 um = 6 x P0 a MPP 0.25): ``round(672 / mpp_nat)`` px del nivel 0 (2688 px a 40x con MPP
0.25), con un tope para biopsias pequeñas de ``roi_max_tissue_fraction`` (10 %) del lado menor del tejido segmentado y un mínimo de ``roi_min_patches`` x P0 (3 x P0). El punto marcado por
el usuario es el CENTRO de la ROI, desplazada si hace falta para no salirse de la lámina (el tamaño no se reduce por ello).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from glioma.explainability.slide_io import Bbox, default_roi, patch_geometry
from glioma.utils.atomic_io import atomic_path

logger = logging.getLogger(__name__)
ROI_COLUMNS: tuple[str, ...] = ("slide_id", "mpp_nat", "x0_roi", "y0_roi", "roi_width_0", "roi_height_0")
SPACES: tuple[str, ...] = ("canvas", "level0")


@dataclass(frozen=True)
class RoiSelection:
    """ROI cuadrada de una lámina en coordenadas del nivel 0."""

    slide_id: str
    mpp_nat: float
    x0: int
    y0: int
    width: int
    height: int

    @property
    def bbox(self) -> Bbox:
        """``(x1, y1, x2, y2)`` del nivel 0."""
        return self.x0, self.y0, self.x0 + self.width, self.y0 + self.height

    def as_row(self) -> dict[str, Any]:
        """Fila del CSV con las columnas de :data:`ROI_COLUMNS`."""
        return dict(zip(ROI_COLUMNS, (self.slide_id, self.mpp_nat, self.x0, self.y0, self.width, self.height)))


def roi_side(mpp_nat: Optional[float], cfg: dict[str, Any], tissue_min_side: Optional[int] = None) -> int:
    """Lado de la ROI (px del nivel 0): ``round(roi_default_um / MPP)`` acotado a ``roi_max_tissue_fraction * tissue_min_side`` (si se conoce) y con un mínimo de ``roi_min_patches * P0`` (3 x P0).

    Args:
        mpp_nat: MPP nativo de la lámina.
        cfg: Sección ``explainability`` de ``config_wsi.yaml``.
        tissue_min_side: Lado menor (px del nivel 0) del tejido segmentado (:func:`glioma.explainability.tissue_mask.tissue_min_side`); ``None`` = sin tope.
    """
    geometry = patch_geometry(mpp_nat, cfg["geometry"], int(cfg["encoder"]["input_px"]))
    side = geometry.roi_default_level0
    if tissue_min_side is None:
        return side
    floor = int(cfg["geometry"]["roi_min_patches"]) * geometry.patch_level0
    capped = max(int(math.floor(float(cfg["geometry"]["roi_max_tissue_fraction"]) * tissue_min_side)), floor)
    if capped < side:
        logger.info("ROI acotada a %d px (%.0f um) por el tejido segmentado (lado menor %d px; fracción máxima %.2f)", capped, capped * geometry.mpp_nat, tissue_min_side,
                    float(cfg["geometry"]["roi_max_tissue_fraction"]))
    return min(side, capped)


def to_level0(point: Sequence[float], scale: Sequence[float], space: str) -> tuple[float, float]:
    """Convierte un punto de píxeles de lienzo (``x * s_x, y * s_y``) o del nivel 0 (``space='level0'``) a coordenadas del nivel 0.

    Raises:
        ValueError: Si ``space`` no es válido, el punto no es finito o ``scale`` no es positiva.
    """
    if space not in SPACES:
        raise ValueError(f"space debe ser uno de {SPACES}, no '{space}'")
    x, y = float(point[0]), float(point[1])
    if not all(map(math.isfinite, (x, y, scale[0], scale[1]))) or scale[0] <= 0 or scale[1] <= 0:
        raise ValueError(f"Punto {point} o escala {list(scale)} inválidos")
    return (x, y) if space == "level0" else (x * float(scale[0]), y * float(scale[1]))


def select_roi(slide_id: str, mpp_nat: Optional[float], dimensions: tuple[int, int], center_level0: Sequence[float], cfg: dict[str, Any],
               tissue_min_side: Optional[int] = None) -> RoiSelection:
    """ROI centrada en ``center_level0``, de lado físico fijo (:func:`roi_side`) y contenida en ``(W0, H0)``.

    Raises:
        ValueError: Si la lámina no declara MPP válido, es menor que la ROI o el centro cae fuera de la lámina.
    """
    width, height = dimensions
    if not (0 <= center_level0[0] <= width and 0 <= center_level0[1] <= height):
        raise ValueError(f"El punto {list(center_level0)} cae fuera de la lámina ({width} x {height} px en el nivel 0)")
    side = roi_side(mpp_nat, cfg, tissue_min_side)
    x1, y1, x2, y2 = default_roi(center_level0, side, dimensions)
    return RoiSelection(slide_id, float(mpp_nat), x1, y1, x2 - x1, y2 - y1)


def read_rois(path: Path) -> pd.DataFrame:
    """Tabla de ROI (vacía con las columnas oficiales si el archivo no existe).

    Raises:
        ValueError: Si el CSV no tiene las columnas esperadas o repite un ``slide_id``.
    """
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame(columns=list(ROI_COLUMNS))
    frame = pd.read_csv(path, dtype={"slide_id": str})
    if list(frame.columns) != list(ROI_COLUMNS):
        raise ValueError(f"{path}: columnas {list(frame.columns)} != {list(ROI_COLUMNS)}")
    if frame["slide_id"].duplicated().any():
        raise ValueError(f"{path}: hay láminas con más de una ROI ({frame['slide_id'][frame['slide_id'].duplicated()].tolist()})")
    return frame


def get_roi(path: Path, slide_id: str) -> Optional[RoiSelection]:
    """ROI registrada de ``slide_id`` o ``None``."""
    frame = read_rois(path)
    rows = frame[frame["slide_id"] == slide_id]
    if rows.empty:
        return None
    r = rows.iloc[0]
    return RoiSelection(slide_id, float(r["mpp_nat"]), int(r["x0_roi"]), int(r["y0_roi"]), int(r["roi_width_0"]), int(r["roi_height_0"]))


def upsert_roi(path: Path, selection: RoiSelection) -> Path:
    """Inserta o REEMPLAZA la ROI de la lámina (una por ``slide_id``) con escritura atómica; conserva el resto de filas."""
    frame = read_rois(path)
    frame = frame[frame["slide_id"] != selection.slide_id]
    new = pd.DataFrame([selection.as_row()])
    frame = (new if frame.empty else pd.concat([frame, new], ignore_index=True)).sort_values("slide_id")
    with atomic_path(Path(path)) as tmp:
        frame[list(ROI_COLUMNS)].to_csv(tmp, index=False)
    logger.info("ROI de %s registrada en %s: bbox nivel 0 %s", selection.slide_id, path, list(selection.bbox))
    return Path(path)
