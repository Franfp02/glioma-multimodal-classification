"""Extractor unificado de embeddings solapados de H-optimus-0: ``wsi`` (``overlap = 0.25``) o ``roi`` (``overlap = 0.90``), sin Trident.

Flujo: MPP nativo -> geometría (``P0``) -> rejilla de parches (nivel 0) -> filtro HEST >= 50 % de tejido (imagen integral) -> codificación.
Salida pesada en ``data/explainability/fine_features/<slide_id>/{ov25_wsi | ov90_roi_<x1>_<y1>_<x2>_<y2>}/``:
``features.npy`` (float16 ``[M, 1536]``), ``coords.npy`` (int64 ``[M, 2]``, esquina superior izquierda en nivel 0),
``tissue_fraction.npy`` y ``meta.json``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from glioma.explainability.encoder import extract_embeddings, load_hoptimus
from glioma.explainability.patch_grid import filter_by_tissue, grid_coords, stride_for
from glioma.explainability.slide_io import Bbox, PatchGeometry, SlideReader, patch_geometry, validate_bbox
from glioma.explainability.tissue_mask import TissueIndex
from glioma.utils.atomic_io import atomic_path, write_json_atomic

logger = logging.getLogger(__name__)
MODES: tuple[str, str] = ("wsi", "roi")
KEY_FIELDS: tuple[str, ...] = ("slide_id", "mode", "region_level0", "overlap", "stride", "patch_level0", "encoder")


@dataclass(frozen=True)
class ExtractionPlan:
    """Parches que se codificarán: región, geometría física, paso y esquinas (nivel 0) con su fracción de tejido."""

    mode: str
    geometry: PatchGeometry
    region: Bbox
    overlap: float
    stride: int
    coords: np.ndarray
    tissue_fraction: np.ndarray
    n_candidates: int


@dataclass(frozen=True)
class ExtractionResult:
    """Resultado de una extracción: carpeta, rutas de los artefactos y si se reutilizó una extracción previa."""

    out_dir: Path
    features_path: Path
    coords_path: Path
    n_patches: int
    reused: bool


def extraction_dir(features_root: Path, slide_id: str, mode: str, region: Sequence[int], overlap: float) -> Path:
    """``<root>/<slide_id>/ov<NN>_wsi`` o ``ov<NN>_roi_<x1>_<y1>_<x2>_<y2>`` (``NN`` = solapamiento en %)."""
    percent = round(100 * overlap)
    tag = f"ov{percent}_wsi" if mode == "wsi" else f"ov{percent}_roi_{'_'.join(str(int(v)) for v in region)}"
    return Path(features_root) / slide_id / tag


def plan_extraction(reader: SlideReader, geojson_path: Path, mode: str, roi_bbox: Optional[Sequence[int]], cfg: dict[str, Any]) -> ExtractionPlan:
    """Calcula la rejilla filtrada por tejido (sin codificar).

    Args:
        reader: Lámina abierta.
        geojson_path: Contorno HEST de la lámina.
        mode: ``wsi`` (toda la lámina) o ``roi`` (``roi_bbox`` obligatorio, nivel 0).
        roi_bbox: ``[x1, y1, x2, y2]`` del nivel 0 (solo ``roi``).
        cfg: Sección ``explainability`` de ``config_wsi.yaml``.

    Raises:
        ValueError: Modo/ROI inconsistentes, MPP fuera de rango, lienzo/parches por encima de los topes o región sin tejido.
    """
    if mode not in MODES:
        raise ValueError(f"mode={mode!r} no válido; opciones {MODES}")
    if (mode == "roi") != (roi_bbox is not None):
        raise ValueError("--mode roi exige --roi-bbox (o --roi-center) y --mode wsi no admite ROI")
    ext = cfg["extraction"]
    geometry = patch_geometry(reader.mpp, cfg["geometry"], int(cfg["encoder"]["input_px"]))
    region = validate_bbox(roi_bbox, reader.dimensions) if mode == "roi" else (0, 0, *reader.dimensions)
    if mode == "roi" and (region[2] - region[0]) * (region[3] - region[1]) > int(cfg["heatmap"]["max_canvas_pixels"]):
        raise ValueError(f"ROI {list(region)} excede max_canvas_pixels={cfg['heatmap']['max_canvas_pixels']}")
    overlap = float(ext["overlap_wsi" if mode == "wsi" else "overlap_roi"])
    stride = stride_for(geometry.patch_level0, overlap)
    candidates = grid_coords(region, geometry.patch_level0, stride)
    tissue = TissueIndex.from_geojson(Path(geojson_path), reader.dimensions, int(ext["mask_downsample"]))
    coords, fractions = filter_by_tissue(candidates, tissue, geometry.patch_level0, float(ext["min_tissue_fraction"]))
    if len(coords) > int(ext["max_patches"]):
        raise ValueError(f"{len(coords)} parches exceden max_patches={ext['max_patches']}: reduce el ROI o sube el tope en la configuración")
    logger.info("Plan %s | %dx (MPP %.4f) | P0=%d px | overlap %.2f -> paso %d px | región %s | %d parches con tejido de %d candidatos",
                mode, geometry.magnification, geometry.mpp_nat, geometry.patch_level0, overlap, stride, list(region), len(coords), len(candidates))
    return ExtractionPlan(mode, geometry, region, overlap, stride, coords, fractions, len(candidates))


def _meta(slide_id: str, plan: ExtractionPlan, cfg: dict[str, Any]) -> dict[str, Any]:
    """Metadatos que identifican una extracción (los ``KEY_FIELDS`` deciden si se puede reutilizar)."""
    return {"slide_id": slide_id, "mode": plan.mode, "region_level0": list(plan.region), "overlap": plan.overlap, "stride": plan.stride,
            "patch_level0": plan.geometry.patch_level0, "input_px": plan.geometry.input_px, "magnification": plan.geometry.magnification,
            "mpp_nat": plan.geometry.mpp_nat, "encoder": cfg["encoder"]["hub_id"], "n_patches": int(len(plan.coords)),
            "n_candidates": plan.n_candidates, "min_tissue_fraction": float(cfg["extraction"]["min_tissue_fraction"])}


def _is_complete(paths: dict[str, Path], meta: dict[str, Any]) -> bool:
    """``True`` si los cuatro archivos existen y ``features.npy``/``coords.npy``/``tissue_fraction.npy`` se pueden abrir con la forma de ``meta`` (no truncados)."""
    if not all(p.is_file() for p in paths.values()):
        return False
    try:
        n = int(meta["n_patches"])
        features = np.load(paths["features.npy"], mmap_mode="r")
        coords, tissue = np.load(paths["coords.npy"], mmap_mode="r"), np.load(paths["tissue_fraction.npy"], mmap_mode="r")
        return features.shape[0] == n and coords.shape == (n, 2) and tissue.shape[0] == n and features.ndim == 2 and features.dtype == np.float16
    except (ValueError, OSError, EOFError):                      # cabecera .npy ilegible o datos truncados (mmap lo detecta al abrir)
        return False


def run_extraction(slide_id: str, reader_factory: Callable[[], SlideReader], geojson_path: Path, mode: str, roi_bbox: Optional[Sequence[int]],
                   cfg: dict[str, Any], features_root: Path, device: torch.device, seed: int, overwrite: bool = False,
                   encoder_factory: Optional[Callable[[], nn.Module]] = None) -> ExtractionResult:
    """Planifica y ejecuta la extracción; reutiliza una extracción previa idéntica y NUNCA la sobrescribe sin ``overwrite``.

    Raises:
        ValueError: Si la carpeta de destino contiene otra extracción (metadatos distintos) y no se pidió ``overwrite``.
    """
    reader = reader_factory()
    try:
        plan = plan_extraction(reader, geojson_path, mode, roi_bbox, cfg)
    finally:
        reader.close()
    out = extraction_dir(features_root, slide_id, mode, plan.region, plan.overlap)
    paths = {name: out / name for name in ("features.npy", "coords.npy", "tissue_fraction.npy", "meta.json")}
    meta = _meta(slide_id, plan, cfg)
    if paths["meta.json"].is_file() and not overwrite:
        import json

        old = json.loads(paths["meta.json"].read_text(encoding="utf-8"))
        if any(old.get(k) != meta[k] for k in KEY_FIELDS) or old.get("n_patches") != meta["n_patches"]:
            raise ValueError(f"{out} contiene otra extracción (metadatos distintos); usa --overwrite para regenerarla")
        if _is_complete(paths, meta):
            logger.info("Extracción ya existente y coherente en %s (%d parches): se reutiliza", out, meta["n_patches"])
            return ExtractionResult(out, paths["features.npy"], paths["coords.npy"], meta["n_patches"], True)
        logger.warning("Extracción incompleta o truncada en %s: se regenera", out)
    started = time.perf_counter()
    encoder = (encoder_factory or (lambda: load_hoptimus(cfg["encoder"], device)))()
    features = extract_embeddings(encoder, reader_factory, plan.coords, plan.geometry, cfg["encoder"], cfg["extraction"], device, seed)
    for key, array in (("features.npy", features), ("coords.npy", plan.coords), ("tissue_fraction.npy", plan.tissue_fraction)):
        with atomic_path(paths[key]) as tmp, open(tmp, "wb") as handle:
            np.save(handle, array)
    write_json_atomic({**meta, "device": str(device), "elapsed_s": round(time.perf_counter() - started, 1)}, paths["meta.json"])
    logger.info("Guardado %s: features %s float16, coords %s", out, features.shape, plan.coords.shape)
    return ExtractionResult(out, paths["features.npy"], paths["coords.npy"], meta["n_patches"], False)
