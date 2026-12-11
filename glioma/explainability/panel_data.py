"""Datos de una fila de panel de interpretabilidad (09e): mapas ya generados por 09d, ROI registrada y parches extremos de la bolsa de referencia.

* ``mode``: ``attention``, ``gradcam_c0``/``gradcam_c1``/``gradcam_c2`` o ``gradcam_pred`` (clase predicha por el ABMIL para la lámina).
* Columnas 1-3: ``ov25_wsi_he.png``, ``ov25_wsi_<mapa>.png`` y ``ov90_roi_<bbox>_<mapa>.png`` (reducidos en memoria con Lanczos).
* Columna 4: parches REALES de la bolsa de referencia (``overlap = 0``, coordenadas de Trident) ordenados por su puntuación global: logit de atención ``u``
  (equivale a ``q`` por ser la ECDF monótona, sin empates por truncamiento) o ``p^c`` del Grad-CAM, siempre a 20x (448 px -> 224 px bicúbico en 40x).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch.nn as nn

from glioma.explainability.abmil_scoring import GlobalCalibration, project_patches
from glioma.explainability.extraction import extraction_dir
from glioma.explainability.heatmap_pipeline import calibrate_slide, load_reference
from glioma.explainability.slide_io import SlideReader, patch_geometry
from glioma.explainability.slide_registry import SlideRecord

logger = logging.getLogger(__name__)
MODES: tuple[str, ...] = ("attention", "gradcam_c0", "gradcam_c1", "gradcam_c2", "gradcam_pred")


@dataclass(frozen=True)
class ColorScale:
    """Barra de color de una fila: ``attention`` (``[0, 1]``) o ``gradcam`` (``vmin``, ``vcenter = 1/C``, ``vmax``)."""

    kind: str
    vmin: float
    vcenter: float
    vmax: float
    cmap: str


@dataclass(frozen=True)
class ReferenceBag:
    """Bolsa de referencia de una lámina: calibración, puntuaciones por parche (``u [K]``, ``p [K, C]``) y coordenadas de nivel 0 ``[K, 2]``."""

    calibration: GlobalCalibration
    u: np.ndarray
    p: np.ndarray
    coords: np.ndarray


@dataclass(frozen=True)
class PanelRow:
    """Todo lo necesario para dibujar una fila (imágenes ya reducidas; coordenadas en píxeles del lienzo original)."""

    slide_id: str
    label: tuple[str, str, str]
    mpp_nat: float
    canvas_size: tuple[int, int]
    downsample: tuple[float, float]
    roi_bbox: tuple[int, int, int, int]
    wsi_he: np.ndarray
    wsi_heat: np.ndarray
    roi_heat: np.ndarray
    top: list[np.ndarray]
    bottom: list[np.ndarray]
    scale: ColorScale


def parse_row_spec(text: str) -> tuple[str, str]:
    """``'<slide_id|patient_id>:<modo>'`` -> ``(consulta, modo)``.

    Raises:
        ValueError: Si el formato es inválido o el modo no es uno de :data:`MODES`.
    """
    query, _, mode = text.rpartition(":")
    if not query or mode not in MODES:
        raise ValueError(f"'{text}' no es '<slide_id>:<modo>' con modo en {MODES}")
    return query, mode


def resolve_mode(mode: str, classes: Sequence[str], pred_class: int) -> tuple[str, Optional[int]]:
    """``(tipo, índice de clase)``: ``('attention', None)`` o ``('gradcam', c)``."""
    if mode == "attention":
        return "attention", None
    index = pred_class if mode == "gradcam_pred" else int(mode.rsplit("c", 1)[1])
    if not 0 <= index < len(classes):
        raise ValueError(f"Modo {mode}: clase {index} fuera de 0..{len(classes) - 1}")
    return "gradcam", index


def rank_patches(scores: np.ndarray, k_top: int, k_bottom: int) -> tuple[np.ndarray, np.ndarray]:
    """Índices de los ``k_top`` mayores (de mayor a menor) y los ``k_bottom`` menores (de menor a mayor); desempate estable por índice.

    Raises:
        ValueError: Si hay menos parches que ``k_top + k_bottom`` o ``scores`` no es 1D finito.
    """
    if scores.ndim != 1 or not np.isfinite(scores).all() or len(scores) < k_top + k_bottom:
        raise ValueError(f"Se necesitan >= {k_top + k_bottom} puntuaciones finitas 1D (hay {scores.shape})")
    order = np.argsort(scores, kind="stable")
    return order[::-1][:k_top].copy(), order[:k_bottom].copy()


def crop_patch(reader: SlideReader, x: int, y: int, patch_level0: int, input_px: int) -> np.ndarray:
    """Parche RGB de ``input_px`` px a 20x: recorte directo (20x) o recorte ``P0`` reducido con bicúbica antialias (40x)."""
    from PIL import Image

    tile = reader.read_region(int(x), int(y), patch_level0, patch_level0)
    if patch_level0 == input_px:
        return tile
    return np.asarray(Image.fromarray(tile).resize((input_px, input_px), Image.BICUBIC))


def fit_image(source: Any, max_px: int) -> np.ndarray:
    """RGB ``uint8`` desde una ruta PNG o un array, con lado mayor ``max_px`` (Lanczos; nunca amplía)."""
    from PIL import Image

    image = Image.open(source).convert("RGB") if isinstance(source, (str, Path)) else Image.fromarray(np.asarray(source))
    factor = min(1.0, max_px / max(image.size))
    if factor < 1.0:
        image = image.resize((max(1, round(image.width * factor)), max(1, round(image.height * factor))), Image.LANCZOS)
    return np.asarray(image)


def _image_size(path: Path) -> tuple[int, int]:
    """``(ancho, alto)`` de un PNG leyendo solo la cabecera."""
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def load_reference_bag(record: SlideRecord, model: nn.Module, classes: Sequence[str], cfg: dict[str, Any]) -> ReferenceBag:
    """Calibración global y puntuaciones de la bolsa de referencia con sus coordenadas (alineadas fila a fila).

    Raises:
        FileNotFoundError / ValueError: Si faltan o no coinciden embeddings y coordenadas de referencia.
    """
    features = load_reference(record, int(cfg["encoder"]["embedding_dim"]))
    if not record.coords_path.is_file():
        raise FileNotFoundError(f"Faltan las coordenadas de referencia {record.coords_path}")
    coords = np.load(record.coords_path)
    if coords.shape != (features.shape[0], 2):
        raise ValueError(f"{record.coords_path.name}: {coords.shape} no coincide con {features.shape[0]} embeddings")
    calibration = calibrate_slide(record, model, classes, cfg)
    u, _, p = project_patches(model, calibration, features, int(cfg["scoring"]["chunk_size"]))
    return ReferenceBag(calibration, u, p, coords)


def _paths(results_root: Path, slide_id: str, roi_bbox: Sequence[int], overlaps: tuple[float, float]) -> tuple[Path, str, str]:
    """``(carpeta de resultados, etiqueta WSI, etiqueta ROI)``."""
    wsi = extraction_dir(Path(), slide_id, "wsi", (0, 0, 1, 1), overlaps[0]).name
    roi = extraction_dir(Path(), slide_id, "roi", roi_bbox, overlaps[1]).name
    return Path(results_root) / slide_id, wsi, roi


def load_panel_row(record: SlideRecord, mode: str, reader: SlideReader, roi_bbox: Sequence[int], bag: ReferenceBag, classes: Sequence[str],
                   cfg: dict[str, Any], results_root: Path) -> PanelRow:
    """Fila de panel de ``record`` en ``mode`` con la ROI ``roi_bbox`` (nivel 0).

    Raises:
        FileNotFoundError: Si faltan los PNG/NPZ de 09d (ejecuta ``09d --mode both --roi-selected`` tras 09c).
        ValueError: Si la clase predicha o la escala del Grad-CAM no coinciden entre el cálculo actual y los mapas guardados.
    """
    ext, pcfg = cfg["extraction"], cfg["panel"]
    geometry = patch_geometry(reader.mpp, cfg["geometry"], int(cfg["encoder"]["input_px"]))
    kind, index = resolve_mode(mode, classes, bag.calibration.pred_class)
    name = "attention" if kind == "attention" else f"gradcam_{classes[index]}"
    out_dir, wsi_tag, roi_tag = _paths(results_root, record.slide_id, roi_bbox, (float(ext["overlap_wsi"]), float(ext["overlap_roi"])))
    npz = "attention" if kind == "attention" else "gradcam"
    needed = [out_dir / f"{wsi_tag}_he.png", out_dir / f"{wsi_tag}_{name}.png", out_dir / f"{roi_tag}_{name}.png",
              out_dir / f"{wsi_tag}_{npz}.npz", out_dir / f"{roi_tag}_{npz}.npz"]
    missing = [str(f) for f in needed if not f.is_file()]
    if missing:
        raise FileNotFoundError(f"Faltan mapas de 09d {missing}: ejecuta 09c y 09d (--mode both --roi-selected) para {record.slide_id}")
    wsi_npz, roi_npz = np.load(needed[3]), np.load(needed[4])
    if int(wsi_npz["pred_class"]) != bag.calibration.pred_class or float(wsi_npz["mpp_nat"]) != float(reader.mpp):
        raise ValueError(f"{record.slide_id}: los mapas guardados no corresponden al modelo/lámina actuales (pred_class o mpp_nat distintos)")
    if kind == "attention":
        scale, score = ColorScale("attention", 0.0, 0.5, 1.0, cfg["heatmap"]["attention_cmap"]), bag.u
    else:
        (vmin, vmax), (vmin_roi, vmax_roi) = ((float(z["vmin_used"]), float(z["vmax_used"])) for z in (wsi_npz, roi_npz))
        if not np.allclose([vmin, vmax], [vmin_roi, vmax_roi]):
            raise ValueError(f"{record.slide_id}: la escala del Grad-CAM difiere entre WSI y ROI ({vmin, vmax} vs {vmin_roi, vmax_roi}); regenera con 09d")
        scale, score = ColorScale("gradcam", vmin, 1.0 / len(classes), vmax, cfg["heatmap"]["gradcam"]["cmap"]), bag.p[:, index]
    top_idx, bottom_idx = rank_patches(score, int(pcfg["top_k"]), int(pcfg["bottom_k"]))
    crop = lambda i: crop_patch(reader, *bag.coords[i], geometry.patch_level0, geometry.input_px)  # noqa: E731
    px = int(pcfg["display_px"])
    mode_label = "Atención (cuantil ECDF)" if kind == "attention" else f"Grad-CAM {classes[index]}" + (" (pred.)" if mode == "gradcam_pred" else "")
    label = (record.patient_id, f"GT {record.molecular_class} · Pred {classes[bag.calibration.pred_class]}", mode_label)
    wsi_he = fit_image(needed[0], px)
    canvas_size = _image_size(needed[0])
    logger.info("%s | %s | ROI %s | top %s | bottom %s", record.short_id, mode, list(roi_bbox), top_idx.tolist(), bottom_idx.tolist())
    return PanelRow(record.slide_id, label, float(reader.mpp), canvas_size, tuple(float(v) for v in wsi_npz["downsample"]), tuple(int(v) for v in roi_bbox),
                    wsi_he, fit_image(needed[1], px), fit_image(needed[2], px), [crop(i) for i in top_idx], [crop(i) for i in bottom_idx], scale)
