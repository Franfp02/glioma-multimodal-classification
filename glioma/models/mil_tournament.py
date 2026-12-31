"""Ejecución de una partición del torneo histopatológico MIL: 4 agregadores, entrenamiento por lámina, validación por paciente.

Por partición (las 20 de ``tournament_partitions.json``, compartidas con el torneo transcriptómico):

1. División de la partición de entrenamiento en ``fit_patients`` (85 %) y ``val_patients`` (15 %, estratificado, congelados en
   ``mil_validation_splits.json``); partición de validación solo se usa para la inferencia final.
2. Se evalúa el desbalance de clases del ``fit`` a nivel de lámina; si supera el umbral se activa el
   ``WeightedRandomSampler`` (ver :mod:`glioma.data.wsi_bags`).
3. Para cada agregador (misma semilla, mismo orden de láminas y misma inicialización Xavier): entrenamiento con *early
   stopping* sobre el AUROC macro-OvR por paciente, restauración de la mejor época e inferencia en la partición de validación.
4. Se guardan (JSON atómico, reanudable) las probabilidades por lámina y por paciente (media de sus láminas), la historia
   de entrenamiento, nº de parámetros, tiempo y picos de RAM/VRAM de cada agregador.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch

from glioma.data.wsi_bags import SlideBagDataset, balance_report, make_loader
from glioma.models.mil_factory import AGGREGATORS
from glioma.models.mil_recipe import prepare_training
from glioma.models.mil_training import TrainSettings, fit, predict_slides_and_patients
from glioma.utils.atomic_io import write_json_atomic
from glioma.utils.efficiency_tracker import EfficiencyTracker

logger = logging.getLogger(__name__)


@dataclass
class MilContext:
    """Datos y configuración compartidos por las 20 particiones."""

    slides: pd.DataFrame                 # láminas de los pacientes de train (patient_id, slide_id, n_patches, path, label)
    manifest: dict[str, Any]             # tournament_partitions.json
    val_splits: dict[str, Any]           # mil_validation_splits.json
    classes: list[str]
    wsi_cfg: dict[str, Any]
    out_dir: Path
    device: torch.device
    aggregators: tuple[str, ...] = AGGREGATORS


def result_path(ctx: MilContext, partition_id: int, aggregator: str) -> Path:
    """Ruta del JSON de resultados de un agregador en una partición."""
    return ctx.out_dir / f"p{partition_id:02d}" / f"{aggregator}.json"


def pending(ctx: MilContext, partition_id: int) -> list[str]:
    """Agregadores aún sin resultado en la partición."""
    return [a for a in ctx.aggregators if not result_path(ctx, partition_id, a).exists()]


def partition_tables(ctx: MilContext, partition_id: int) -> dict[str, pd.DataFrame]:
    """Tablas de láminas ``fit`` / ``val`` / ``test`` de una partición (pacientes disjuntos)."""
    part, split = ctx.manifest["partitions"][partition_id], ctx.val_splits["splits"][partition_id]
    tables = {"fit": split["fit_patients"], "val": split["val_patients"], "test": part["test_patients"]}
    out = {name: ctx.slides[ctx.slides["patient_id"].isin(set(ids))].reset_index(drop=True) for name, ids in tables.items()}
    if set(split["fit_patients"]) & set(split["val_patients"]) or set(split["fit_patients"]) | set(split["val_patients"]) != set(
            p for p in part["train_patients"] if p in set(ctx.slides["patient_id"])):
        raise ValueError(f"p{partition_id:02d}: fit/val no reproducen la partición de entrenamiento")
    if set(part["test_patients"]) & (set(split["fit_patients"]) | set(split["val_patients"])):
        raise ValueError(f"p{partition_id:02d}: fuga de pacientes entre la partición de validación y partición de entrenamiento")
    return out


def train_one_aggregator(ctx: MilContext, partition_id: int, name: str, tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Entrena y evalúa un agregador en una partición y devuelve el contenido serializable de sus resultados."""
    wsi = ctx.wsi_cfg
    seed = ctx.val_splits["splits"][partition_id]["seed"]
    prep = prepare_training(name, tables["fit"], tables["val"], wsi, len(ctx.classes), ctx.device, seed)
    model, train_loader, val_loader, params = prep.model, prep.train_loader, prep.val_loader, prep.params
    use_sampler, loader_cfg = prep.weighted_sampling, wsi["dataloader"]
    tag = f"[p{partition_id:02d}|{name}]"
    with EfficiencyTracker(f"05_{name}_p{partition_id:02d}", write_csv=False, track_gpu=ctx.device.type == "cuda") as tracker:
        result = fit(model, train_loader, val_loader, tables["val"], TrainSettings.from_config(wsi["training"]), ctx.device,
                     seed, tag)
        test_loader = make_loader(SlideBagDataset(tables["test"]), loader_cfg, seed=seed, persistent=False)
        slide_proba, patients, y_true, proba, test_loss = predict_slides_and_patients(model, test_loader, tables["test"],
                                                                                    ctx.device, seed)
    del train_loader, val_loader, test_loader, model, prep
    gc.collect()
    if ctx.device.type == "cuda":
        torch.cuda.empty_cache()
    test = tables["test"]
    return {"partition_id": partition_id, "aggregator": name, "seed": seed, "patients": patients, "y_true": y_true.tolist(),
            "proba": proba.tolist(), "slides": {"slide_id": test["slide_id"].tolist(), "patient_id": test["patient_id"].tolist(),
                                                "proba": slide_proba.tolist()}, "test_loss_slide": test_loss,
            "n_params": params, "best_epoch": result.best_epoch, "stopped_epoch": result.stopped_epoch,
            "best_val_auroc": result.best_val_auroc, "best_val_loss": result.best_val_loss, "history": result.history,
            "weighted_sampling": use_sampler, "seconds": tracker.metrics["elapsed_seconds"],
            "ram_peak_mb": tracker.metrics["ram_peak_mb"], "vram_peak_mb": tracker.metrics["vram_peak_mb"],
            "vram_peak_reserved_mb": tracker.metrics["vram_peak_reserved_mb"]}


def run_partition(ctx: MilContext, partition_id: int, only: Optional[list[str]] = None) -> bool:
    """Ejecuta (o reanuda) los agregadores pendientes de una partición. Devuelve ``True`` si calculó algo."""
    todo = [a for a in pending(ctx, partition_id) if only is None or a in only]
    if not todo:
        return False
    tables = partition_tables(ctx, partition_id)
    balance = balance_report(tables["fit"]["label"], len(ctx.classes),
                             ctx.wsi_cfg["mil_tournament"]["class_balancing"]["imbalance_ratio_threshold"])
    write_json_atomic({"partition_id": partition_id, "fold": ctx.manifest["partitions"][partition_id]["fold"],
                       "repeat": ctx.manifest["partitions"][partition_id]["repeat"],
                       "n_slides": {k: len(v) for k, v in tables.items()},
                       "n_patients": {k: int(v["patient_id"].nunique()) for k, v in tables.items()},
                       "val_patients": ctx.val_splits["splits"][partition_id]["val_patients"], "class_balance_fit_slides": balance,
                       "classes": ctx.classes}, ctx.out_dir / f"p{partition_id:02d}" / "partition_info.json")
    logger.info("[p%02d] láminas fit/val/test = %d/%d/%d | razón de desbalance %.2f -> muestreo ponderado: %s", partition_id,
                len(tables["fit"]), len(tables["val"]), len(tables["test"]), balance["imbalance_ratio"], balance["weighted_sampling"])
    for name in todo:
        payload = train_one_aggregator(ctx, partition_id, name, tables)
        write_json_atomic(payload, result_path(ctx, partition_id, name))
        logger.info("[p%02d|%s] listo: mejor época %d/%d, AUROC val %.4f, %.0f s, VRAM %.0f MB, %s parámetros", partition_id, name,
                    payload["best_epoch"], payload["stopped_epoch"], payload["best_val_auroc"], payload["seconds"],
                    payload["vram_peak_mb"], f"{payload['n_params']['trainable_parameters']:,}")
    return True
