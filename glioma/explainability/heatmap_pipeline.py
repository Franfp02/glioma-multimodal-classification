"""Generación de mapas de calor de una lámina: embeddings solapados -> puntuaciones (ECDF y Grad-CAM) -> lienzo -> ``.npz`` y ``.png``.

Entradas: embeddings de REFERENCIA (``overlap = 0``, del pipeline) para la calibración global y embeddings solapados de
:mod:`glioma.explainability.extraction` (``ov25_wsi`` u ``ov90_roi_<bbox>``) para la proyección local.
Salidas en ``results/explainability/<slide_id>/``: por mapa un ``.npz`` comprimido (``score_map``, ``tissue_mask``, ``bbox_level0``,
``downsample``, ``pred_class``, ``slide_probs``, ``mpp_nat``, más ``classes``, ``patch_count`` y la escala del Grad-CAM ``delta_global``,
``tau_used``, ``vmin_used``, ``vmax_used``), las imágenes ``.png`` limpias (sin texto ni bordes) y
un ``*_summary.json`` con las estadísticas del mapa.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch.nn as nn

from glioma.explainability import canvas
from glioma.explainability.abmil_scoring import GlobalCalibration, calibrate_global, project_patches
from glioma.explainability.extraction import extraction_dir
from glioma.explainability.heatmap_render import GradcamScale, draw_roi_box, render_attention, render_gradcam, resolve_gradcam_scale
from glioma.explainability.slide_io import SlideReader, patch_geometry, validate_bbox
from glioma.explainability.slide_registry import SlideRecord
from glioma.explainability.tissue_mask import canvas_tissue_mask
from glioma.utils.atomic_io import atomic_path, write_json_atomic

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeatmapResult:
    """Archivos escritos y resumen de una generación de mapas de calor."""

    tag: str
    out_dir: Path
    files: list[Path]
    summary: dict[str, Any]


def load_reference(record: SlideRecord, embedding_dim: int) -> np.ndarray:
    """Embeddings de referencia (``overlap = 0``, ``float16 [K, D]``) abiertos con ``mmap`` y validados contra ``wsi_patch_counts.csv``.

    Raises:
        FileNotFoundError: Si falta el ``.npy``.
        ValueError: Si la forma o el tipo no coinciden con el registro del pipeline.
    """
    if not record.features_path.is_file():
        raise FileNotFoundError(f"Faltan los embeddings de referencia {record.features_path}")
    features = np.load(record.features_path, mmap_mode="r")
    if features.dtype != np.float16 or features.shape != (record.n_patches, embedding_dim):
        raise ValueError(f"{record.features_path.name}: {features.dtype}{features.shape} != float16({record.n_patches}, {embedding_dim})")
    return features


def load_local(directory: Path, slide_id: str, region: Sequence[int], patch_level0: int, embedding_dim: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """``(features, coords, meta)`` de una extracción solapada, comprobando que sus metadatos corresponden a la lámina, región y ``P0`` pedidos.

    Raises:
        FileNotFoundError: Si falta la extracción (ejecuta antes 09c).
        ValueError: Si los metadatos o las formas son incoherentes.
    """
    directory = Path(directory)
    if not (directory / "meta.json").is_file():
        raise FileNotFoundError(f"Falta la extracción {directory}: ejecuta antes scripts/09c_extract_overlap_features.py")
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    expected = {"slide_id": slide_id, "region_level0": list(region), "patch_level0": patch_level0}
    bad = {k: (meta.get(k), v) for k, v in expected.items() if meta.get(k) != v}
    if bad:
        raise ValueError(f"{directory}: metadatos incoherentes (extraído, esperado) {bad}")
    features, coords = np.load(directory / "features.npy", mmap_mode="r"), np.load(directory / "coords.npy")
    if features.dtype != np.float16 or features.shape != (len(coords), embedding_dim) or len(coords) != meta["n_patches"]:
        raise ValueError(f"{directory}: features {features.dtype}{features.shape}, coords {coords.shape} y n_patches={meta['n_patches']} incoherentes")
    return features, coords, meta


def calibrate_slide(record: SlideRecord, model: nn.Module, classes: Sequence[str], cfg: dict[str, Any]) -> GlobalCalibration:
    """FASE A de una lámina con su bolsa de referencia y los parámetros de ``delta_global`` de ``heatmap.gradcam``."""
    gradcam = cfg["heatmap"]["gradcam"]
    return calibrate_global(model, load_reference(record, int(cfg["encoder"]["embedding_dim"])), classes, float(gradcam["delta_percentile"]),
                            float(gradcam["delta_floor"]), int(cfg["scoring"]["chunk_size"]))


def _save_png(path: Path, rgb: np.ndarray) -> Path:
    """PNG sin pérdida (atómico) de una imagen RGB ``uint8`` tal cual (sin ejes, texto ni bordes)."""
    from PIL import Image

    with atomic_path(path) as tmp:
        Image.fromarray(rgb).save(tmp, format="PNG", compress_level=3)
    return path


def _save_npz(path: Path, **arrays: Any) -> Path:
    """``.npz`` comprimido (atómico)."""
    with atomic_path(path) as tmp, open(tmp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    return path


def _canvas_box(roi: Sequence[int], spec: canvas.CanvasSpec) -> tuple[float, float, float, float]:
    """``[x1, y1, x2, y2]`` del ROI (nivel 0) en píxeles del lienzo ``spec``."""
    x1, y1, x2, y2 = (float(v) for v in roi)
    return (x1 - spec.region[0]) / spec.s_x, (y1 - spec.region[1]) / spec.s_y, (x2 - spec.region[0]) / spec.s_x, (y2 - spec.region[1]) / spec.s_y


def _canvas_and_base(reader: SlideReader, mode: str, region: tuple[int, int, int, int], heatmap_cfg: dict[str, Any]) -> tuple[canvas.CanvasSpec, np.ndarray]:
    """Lienzo y H&E base: miniatura con escalas exactas (WSI) o recorte nativo del nivel 0 (ROI, 1:1)."""
    if mode == "wsi":
        spec = canvas.CanvasSpec.for_wsi(reader.dimensions, int(heatmap_cfg["wsi_canvas_max_side"]))
        base, (s_x, s_y) = reader.read_overview(int(heatmap_cfg["wsi_canvas_max_side"]))
        if base.shape[:2] != (spec.height, spec.width) or not np.allclose([s_x, s_y], [spec.s_x, spec.s_y]):
            raise ValueError(f"Miniatura {base.shape[:2]} y escalas ({s_x:.4f}, {s_y:.4f}) no coinciden con el lienzo {spec.height}x{spec.width}")
        return spec, base
    spec = canvas.CanvasSpec.for_roi(region)
    if spec.width * spec.height > int(heatmap_cfg["max_canvas_pixels"]):
        raise ValueError(f"Lienzo {spec.width}x{spec.height} excede max_canvas_pixels={heatmap_cfg['max_canvas_pixels']}")
    return spec, reader.read_region(region[0], region[1], spec.width, spec.height)


def generate_heatmaps(record: SlideRecord, model: nn.Module, classes: Sequence[str], reader: SlideReader, mode: str,
                      roi_bbox: Optional[Sequence[int]], cfg: dict[str, Any], features_root: Path, results_root: Path,
                      calibration: Optional[GlobalCalibration] = None, marker_roi: Optional[Sequence[int]] = None) -> HeatmapResult:
    """Mapas de calor de atención y Grad-CAM (todas las clases) de una lámina, en ``results_root/<slide_id>/``.

    ``calibration`` permite reutilizar la FASE A al generar varios mapas (WSI y ROI) de la misma lámina. Todos los mapas se recortan al contorno
    HEST (``record.geojson_path``). Con ``mode='wsi'`` y ``marker_roi`` (``[x1, y1, x2, y2]`` del nivel 0) se escriben además las variantes
    ``*_roi.png`` con el recuadro del ROI como última capa (los ``.png`` sin sufijo quedan limpios: el compositor 09e dibuja su propio recuadro vectorial).

    Raises:
        FileNotFoundError / ValueError: Si faltan o son incoherentes los embeddings de referencia o los solapados.
    """
    ext, hm = cfg["extraction"], cfg["heatmap"]
    geometry = patch_geometry(reader.mpp, cfg["geometry"], int(cfg["encoder"]["input_px"]))
    region = validate_bbox(roi_bbox, reader.dimensions) if mode == "roi" else (0, 0, *reader.dimensions)
    overlap = float(ext["overlap_wsi" if mode == "wsi" else "overlap_roi"])
    directory = extraction_dir(features_root, record.slide_id, mode, region, overlap)
    dim = int(cfg["encoder"]["embedding_dim"])
    features, coords, meta = load_local(directory, record.slide_id, region, geometry.patch_level0, dim)
    calibration = calibration or calibrate_slide(record, model, classes, cfg)
    scale: GradcamScale = resolve_gradcam_scale(hm["gradcam"], calibration.delta_global, calibration.n_classes)
    logger.info("Grad-CAM | escala %s | delta_global=%.6f | vmin=%.6f vcenter=%.6f vmax=%.6f | tau=%.6f", "adaptativa" if scale.adaptive else "manual",
                scale.delta_global, scale.vmin, scale.vcenter, scale.vmax, scale.tau)
    u, q, p = project_patches(model, calibration, features, int(cfg["scoring"]["chunk_size"]))
    logger.info("FASE B | M=%d | u in [%.3f, %.3f] | p^pred in [%.5f, %.5f] (neutro %.4f)", len(u), u.min(), u.max(),
                p[:, calibration.pred_class].min(), p[:, calibration.pred_class].max(), 1.0 / calibration.n_classes)
    spec, base = _canvas_and_base(reader, mode, region, hm)
    total, count = canvas.accumulate(spec, coords, np.column_stack([q, p]), geometry.patch_level0)
    average = canvas.average(total, count)
    tissue = count > 0
    tag, out_dir = directory.name, Path(results_root) / record.slide_id
    common = dict(tissue_mask=tissue, patch_count=count, bbox_level0=np.array(region, dtype=np.int64), downsample=spec.downsample,
                  pred_class=np.int64(calibration.pred_class), slide_probs=calibration.slide_probs, mpp_nat=np.float64(geometry.mpp_nat),
                  classes=np.array(classes), delta_global=np.float64(scale.delta_global), tau_used=np.float64(scale.tau),
                  vmin_used=np.float64(scale.vmin), vmax_used=np.float64(scale.vmax))
    clip = mode == "wsi" and bool(hm.get("clip_to_geojson", False))                                   # el recorte HEST solo existe en --mode wsi; roi lo ignora
    hm = {**hm, "clip_to_geojson": clip}
    geo = canvas_tissue_mask(record.geojson_path, region, spec.width, spec.height, spec.s_x, spec.s_y) if clip else np.ones_like(tissue)
    if clip:
        logger.info("Recorte .geojson: máscara = %.1f %% del lienzo (%.1f %% de los píxeles con parches queda fuera del contorno)", 100 * geo.mean(),
                    100 * float((tissue & ~geo).sum() / max(int(tissue.sum()), 1)))
    box = _canvas_box(marker_roi, spec) if mode == "wsi" and marker_roi is not None else None
    files = [_save_png(out_dir / f"{tag}_he.png", base)]
    files.append(_save_npz(out_dir / f"{tag}_attention.npz", score_map=average[0], **common))
    attention = render_attention(base, average[0], tissue, geo, hm)
    files.append(_save_png(out_dir / f"{tag}_attention.png", attention))
    if box is not None:
        files.append(_save_png(out_dir / f"{tag}_attention_roi.png", draw_roi_box(attention, box, hm["roi_box"])))
    gradcam = average[1:]
    files.append(_save_npz(out_dir / f"{tag}_gradcam.npz", score_map=gradcam, **common))
    visible = {}
    for index, name in enumerate(classes):
        image, visible[name] = render_gradcam(base, gradcam, index, tissue, geo, scale, hm)
        files.append(_save_png(out_dir / f"{tag}_gradcam_{name}.png", image))
        if box is not None:
            files.append(_save_png(out_dir / f"{tag}_gradcam_{name}_roi.png", draw_roi_box(image, box, hm["roi_box"])))
    summary = {"slide_id": record.slide_id, "tag": tag, "mode": mode, "bbox_level0": list(region), "canvas": [spec.width, spec.height],
               "downsample": spec.downsample.tolist(), "n_patches": int(len(coords)), "patch_level0": geometry.patch_level0,
               "stride": meta["stride"], "overlap": overlap, "true_class": record.molecular_class, "pred_class": classes[calibration.pred_class],
               "slide_probs": dict(zip(classes, calibration.slide_probs.tolist())), "k_global": calibration.k_global,
               "gradcam_range_per_class": {n: [float(p[:, i].min()), float(p[:, i].max())] for i, n in enumerate(classes)},
               "delta_global": scale.delta_global, "tau_used": scale.tau, "vmin_used": scale.vmin, "vcenter": scale.vcenter, "vmax_used": scale.vmax,
               "gradcam_scale": "adaptive" if scale.adaptive else "manual", "gradcam_visible_tissue_fraction": visible}
    files.append(write_json_atomic(summary, out_dir / f"{tag}_summary.json"))
    if max(visible.values()) < 0.01:
        logger.warning("Solo <1 %% de los píxeles pintados del Grad-CAM tiene |p - 1/C| >= tau (delta_global=%.6f; rango de p^pred %.5f-%.5f): "
                       "el heatmap saldrá casi uniforme (color neutro)", scale.delta_global, *summary["gradcam_range_per_class"][classes[calibration.pred_class]])
    logger.info("Heatmaps %s: %d archivos en %s | fracción con señal (|p-1/C| >= tau) por clase %s", tag, len(files), out_dir, {k: round(v, 4) for k, v in visible.items()})
    return HeatmapResult(tag, out_dir, files, summary)
