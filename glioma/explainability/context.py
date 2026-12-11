"""Contexto común de los scripts 09x: configuración, rutas (entradas/salidas), modelo ABMIL congelado y argumentos de línea de comandos."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn

from glioma.explainability.roi_registry import get_roi, roi_side
from glioma.explainability.slide_io import Bbox, default_roi, validate_bbox
from glioma.explainability.tissue_mask import tissue_min_side
from glioma.models.final_test_inference import read_wsi_metadata
from glioma.models.final_wsi import load_final_model
from glioma.utils.config import load_config, resolve_paths
from glioma.utils.model_io import load_torch_checkpoint

logger = logging.getLogger(__name__)
OUTPUT_KEYS: tuple[str, ...] = ("tables_dir", "plots_dir", "efficiency_dir", "metrics_dir")


@dataclass(frozen=True)
class ExplainContext:
    """Configuración (``explainability`` de ``config_wsi.yaml``) y rutas: entradas bajo ``--data-root`` y salidas bajo ``--output-root``."""

    cfg: dict[str, Any]
    paths: dict[str, Path]
    seed: int

    @property
    def checkpoint(self) -> Path:
        """ABMIL definitivo (06b), congelado."""
        return self.paths["final_models_dir"] / "abmil_final_model.pt"


def build_context(data_root: Path, output_root: Path) -> ExplainContext:
    """Rutas de entrada de ``data_root`` y de salida (claves ``explainability_*`` y de eficiencia) de ``output_root``."""
    cfg_global = load_config("global")
    inputs, outputs = resolve_paths(data_root, cfg_global), resolve_paths(output_root, cfg_global)
    merged = {**inputs, **{k: v for k, v in outputs.items() if k.startswith("explainability") or k in OUTPUT_KEYS}}
    return ExplainContext(load_config("wsi")["explainability"], merged, int(cfg_global["reproducibility"]["master_seed"]))


def load_abmil(ctx: ExplainContext, device: torch.device) -> tuple[nn.Module, tuple[str, ...]]:
    """ABMIL definitivo en ``eval()`` (tras verificar su manifiesto SHA-256) y los nombres de clase del checkpoint."""
    read_wsi_metadata(ctx.checkpoint)
    model = load_final_model(ctx.checkpoint, device)
    classes = tuple(load_torch_checkpoint(ctx.checkpoint)["meta"]["classes"])
    logger.info("ABMIL cargado de %s | clases %s | dispositivo %s", ctx.checkpoint, classes, device)
    return model, classes


def add_common_args(parser: argparse.ArgumentParser, root: Path) -> None:
    """``--data-root`` / ``--output-root`` (pruebas bajo ``scratch/``) y ``--device``."""
    parser.add_argument("--data-root", type=Path, default=root, help="raíz de las entradas (partición, manifiestos, embeddings y checkpoint)")
    parser.add_argument("--output-root", type=Path, default=root, help="raíz de las salidas (data/explainability, results/explainability y registros)")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:N")


def add_roi_args(parser: argparse.ArgumentParser) -> None:
    """``--roi-bbox X1 Y1 X2 Y2`` o ``--roi-center X Y`` (nivel 0; el centro usa el tamaño por defecto según la magnificación)."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--roi-bbox", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="ROI en píxeles del nivel 0")
    group.add_argument("--roi-selected", action="store_true", help="usa la ROI registrada por 09a en selected_rois.csv")
    group.add_argument("--roi-center", type=float, nargs=2, metavar=("X", "Y"), help="centro del ROI (nivel 0); lado físico de 672 um acotado al 10 %% del tejido (suelo 3 x P0)")


def resolve_device(name: str) -> torch.device:
    """``auto`` -> ``cuda`` si hay GPU y ``cpu`` si no."""
    return torch.device("cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name)


def resolve_roi(opts: argparse.Namespace, dimensions: tuple[int, int], mpp_nat: Optional[float], cfg: dict[str, Any],
                slide_id: Optional[str] = None, rois_csv: Optional[Path] = None, geojson_path: Optional[Path] = None) -> Optional[Bbox]:
    """ROI del nivel 0 pedido en la línea de comandos (``None`` si no se pidió ninguno).

    Raises:
        ValueError: Si el MPP no permite fijar el tamaño por defecto, el ROI sale de la lámina o ``--roi-selected`` no encuentra la lámina.
    """
    if getattr(opts, "roi_selected", False):
        selection = get_roi(rois_csv, slide_id) if rois_csv is not None and slide_id is not None else None
        if selection is None:
            raise ValueError(f"{slide_id} no tiene ROI en {rois_csv}: regístrala antes con scripts/09a_select_rois.py")
        return validate_bbox(selection.bbox, dimensions)
    if getattr(opts, "roi_bbox", None) is not None:
        return tuple(int(v) for v in opts.roi_bbox)
    if getattr(opts, "roi_center", None) is not None:
        side = roi_side(mpp_nat, cfg, tissue_min_side(geojson_path) if geojson_path is not None else None)
        return default_roi(opts.roi_center, side, dimensions)
    return None


def need_roi(modes: Sequence[str], roi: Optional[Bbox]) -> None:
    """Exige ROI cuando hay modo ``roi``.

    Raises:
        ValueError: Si falta el ROI.
    """
    if "roi" in modes and roi is None:
        raise ValueError("El modo roi exige --roi-bbox X1 Y1 X2 Y2 o --roi-center X Y")
