"""Control de calidad y mini-EDA de cada ``.svs`` (OpenSlide) ANTES de gastar GPU en Trident.

Por lámina se registra: legibilidad (apertura + lectura de miniatura), fabricante, MPP x/y, aumento nominal, dimensiones
del nivel 0, niveles piramidales, peso en MB y el factor de reducción necesario para llegar a 20x (0.5 µm/px).

Criterios de FALLO (la lámina se registra en el informe de errores y no se procesa):
    * no se abre / no se puede leer la miniatura;
    * sin MPP (Trident no puede estandarizar a 0.5 µm/px);
    * MPP nativo > ``target_mpp x (1 + mpp_tolerance)``: resolución inferior a 20x (no se puede sobremuestrear).
Solo AVISO (columna ``flags``): MPP x/y discrepantes, miniatura uniforme (lámina en blanco).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from glioma.utils.atomic_io import write_csv_atomic
from glioma.utils.config import load_config

logger = logging.getLogger(__name__)

QC_COLUMNS: tuple[str, ...] = (
    "batch", "patient_id", "file_id", "slide_id", "readable", "vendor", "mpp_x", "mpp_y", "objective_power",
    "width", "height", "level_count", "size_mb", "downsample_to_target", "flags", "error", "qc_pass", "qc_reason")
MPP_KEYS: tuple[str, str] = ("openslide.mpp-x", "openslide.mpp-y")
POWER_KEYS: tuple[str, ...] = ("openslide.objective-power", "aperio.AppMag")


@dataclass(frozen=True)
class QCSettings:
    """Umbrales de QC (sección ``pipeline.qc`` de ``config_wsi.yaml``)."""

    target_mpp: float = 0.5
    mpp_tolerance: float = 0.10
    mpp_xy_tolerance: float = 0.05
    thumbnail_size: int = 256
    min_patches_per_slide: int = 1

    @classmethod
    def from_config(cls) -> "QCSettings":
        """Lee ``pipeline.qc`` de ``config_wsi.yaml``."""
        return cls(**load_config("wsi")["pipeline"]["qc"])


def _number(properties: Any, keys: tuple[str, ...]) -> Optional[float]:
    """Primer valor numérico positivo entre ``keys`` de las propiedades de OpenSlide (``None`` si no hay)."""
    for key in keys:
        try:
            value = float(properties.get(key, ""))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None


def inspect_slide(path: Path, settings: QCSettings) -> dict[str, Any]:
    """Abre ``path`` con OpenSlide y devuelve la fila de QC (sin ``batch``/``patient_id``/``file_id``/``slide_id``).

    Nunca lanza por una lámina corrupta: el error queda en ``error`` y ``readable=False``.
    """
    import openslide

    row: dict[str, Any] = {"readable": False, "size_mb": round(Path(path).stat().st_size / 1e6, 2) if Path(path).exists()
                           else None, "flags": "", "error": ""}
    try:
        slide = openslide.OpenSlide(str(path))
    except Exception as exc:  # OpenSlideError, OSError, ...
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    try:
        props = slide.properties
        width, height = slide.dimensions
        thumb = np.asarray(slide.get_thumbnail((settings.thumbnail_size, settings.thumbnail_size)).convert("RGB"))
        mpp_x, mpp_y = _number(props, MPP_KEYS[:1]), _number(props, MPP_KEYS[1:])
        flags = []
        if mpp_x and mpp_y and abs(mpp_x - mpp_y) / mpp_x > settings.mpp_xy_tolerance:
            flags.append("mpp_xy_discrepante")
        if float(thumb.std()) == 0.0:
            flags.append("miniatura_uniforme")
        row.update(readable=True, vendor=props.get("openslide.vendor", ""), mpp_x=mpp_x, mpp_y=mpp_y,
                   objective_power=_number(props, POWER_KEYS), width=int(width), height=int(height),
                   level_count=int(slide.level_count), flags=";".join(flags),
                   downsample_to_target=round(settings.target_mpp / mpp_x, 3) if mpp_x else None)
    except Exception as exc:
        row.update(readable=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        slide.close()
    return row


def qc_failure_reason(row: dict[str, Any], settings: QCSettings) -> Optional[str]:
    """Motivo de fallo del QC (``None`` si la lámina es apta para Trident)."""
    if not row.get("readable"):
        return f"ilegible: {row.get('error') or 'sin detalle'}"
    if not row.get("mpp_x"):
        return "sin MPP en los metadatos: no se puede estandarizar a 0.5 µm/px"
    if row["mpp_x"] > settings.target_mpp * (1 + settings.mpp_tolerance):
        return f"MPP nativo {row['mpp_x']:.4f} > {settings.target_mpp * (1 + settings.mpp_tolerance):.4f}: inferior a 20x"
    return None


def write_qc_table(rows: list[dict[str, Any]], csv_path: Path) -> pd.DataFrame:
    """Fusiona ``rows`` con el CSV existente (las láminas repetidas se reemplazan) y lo escribe de forma atómica."""
    csv_path = Path(csv_path)
    new = pd.DataFrame(rows).reindex(columns=list(QC_COLUMNS))
    if csv_path.exists():
        old = pd.read_csv(csv_path, dtype={"file_id": str})
        new = pd.concat([old[~old["file_id"].isin(new["file_id"])].reindex(columns=list(QC_COLUMNS)), new])
    new = new.sort_values(["patient_id", "file_id"]).reset_index(drop=True)
    write_csv_atomic(new, csv_path)
    return new
