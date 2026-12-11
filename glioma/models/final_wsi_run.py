"""Flujo del ajuste definitivo histopatológico (descripción de las tablas, guardado y verificación del modelo).

El módulo reúne la lógica que invoca ``scripts/06b_train_final_wsi.py``, que queda limitado a la interfaz de línea de comandos.
El entrenamiento propiamente dicho reside en :mod:`glioma.models.final_wsi`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from glioma.data.wsi_bags import balance_report
from glioma.evaluation.training_curves import training_curves_figure
from glioma.models.final_wsi import load_final_model, save_final_model
from glioma.models.mil_factory import forward_bag
from glioma.models.mil_training import FitResult
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic
from glioma.utils.integrity import file_sha256
from glioma.utils.model_io import write_manifest

logger = logging.getLogger(__name__)
SMALL_SLIDE_PATCHES: int = 100  # umbral de aviso (sin exclusión) para láminas con muy pocos parches de tejido


def describe(slides: pd.DataFrame, classes: list[str], threshold: float, name: str, training: bool) -> dict[str, Any]:
    """Resumen de una tabla de láminas (``name`` es ``fit`` o ``val``) y de las láminas con pocos parches.

    Solo la tabla de entrenamiento (``training=True``) informa de la razón de desbalance y de la decisión de muestreo ponderado. La
    validación se recorre en orden, sin *sampler*, y se evalúa promediando las probabilidades de las láminas de cada paciente.
    """
    counts = np.bincount(slides["label"].to_numpy(dtype=int), minlength=len(classes))
    out: dict[str, Any] = {"n_slides": len(slides), "n_patients": int(slides["patient_id"].nunique()), "slides_per_class": counts.tolist()}
    msg = "[%s] %d láminas de %d pacientes | láminas por clase %s" % (name, len(slides), out["n_patients"], dict(zip(classes, counts.tolist())))
    if training:
        balance = balance_report(slides["label"], len(classes), threshold)
        out["balance"] = balance
        msg += " | razón de desbalance %.2f (muestreo ponderado: %s)" % (balance["imbalance_ratio"], balance["weighted_sampling"])
    else:
        msg += " | sin muestreo ponderado (se evalúa promediando por paciente)"
    logger.info(msg)
    small = slides[slides["n_patches"] < SMALL_SLIDE_PATCHES]
    if len(small):
        logger.warning("%d láminas con menos de %d parches (se conservan, como en el torneo): %s", len(small), SMALL_SLIDE_PATCHES,
                       dict(zip(small["slide_id"], small["n_patches"])))
    out["small_slides"] = dict(zip(small["slide_id"], small["n_patches"].astype(int)))
    return out


def roundtrip_check(model: torch.nn.Module, path: Path, slides: pd.DataFrame, device: torch.device, n_slides: int = 3) -> float:
    """Recarga el modelo guardado y compara sus logits con los del modelo en memoria en ``n_slides`` láminas (modo ``eval``).

    Raises:
        RuntimeError: Si la diferencia máxima de logits supera ``1e-5``.
    """
    reloaded, diffs = load_final_model(path, device), []
    model.eval()
    with torch.no_grad():
        for row in slides.sample(n=min(n_slides, len(slides)), random_state=0).itertuples():
            x = torch.from_numpy(np.array(np.load(row.path, mmap_mode="r"))).float().unsqueeze(0).to(device)
            label = torch.tensor([row.label], device=device)
            a, _ = forward_bag(model, x, label, torch.nn.CrossEntropyLoss())
            b, _ = forward_bag(reloaded, x, label, torch.nn.CrossEntropyLoss())
            diffs.append(float((a - b).abs().max()))
    if max(diffs) > 1e-5:
        raise RuntimeError(f"El modelo recargado no reproduce los logits (diferencia máx. {max(diffs):.3g})")
    return max(diffs)


def save_outputs(task: str, model: torch.nn.Module, result: FitResult, train_info: dict[str, Any], info: dict[str, Any],
                 split: dict[str, Any], fit_slides: pd.DataFrame, classes: list[str], cfg_w: dict[str, Any], name: str, seed: int,
                 device: torch.device, model_dir: Path, out_paths: dict[str, Path]) -> None:
    """Guarda pesos, historia, metadatos y manifiesto, y verifica la ida y vuelta del punto de control."""
    stopping = {"best_epoch": result.best_epoch, "stopped_epoch": result.stopped_epoch, "best_val_auroc_patient": result.best_val_auroc,
                "best_val_loss": result.best_val_loss, "settings": train_info["settings"]}
    meta = {"aggregator": name, "aggregator_config": {k: v for k, v in cfg_w["aggregators"][name].items() if k != "loss"},
            "classes": classes, "seed": seed, "early_stopping": stopping, "n_fit_slides": len(fit_slides),
            "n_fit_patients": len(split["fit_patients"]), "n_val_patients": len(split["val_patients"]),
            "validation_split": out_paths["final_validation_split"].name,
            "validation_split_sha256": file_sha256(out_paths["final_validation_split"]), "weighted_sampling": train_info["weighted_sampling"],
            "embedding": cfg_w["feature_extraction"]["model_name"], "embedding_dim": cfg_w["feature_extraction"]["embedding_dim"],
            "decision_post_hoc": "agregador elegido por parsimonia tras observar el torneo"}
    ckpt = save_final_model(model, model_dir / f"{name}_final_model.pt", meta)
    diff = roundtrip_check(model, ckpt, fit_slides, device)
    write_csv_atomic(pd.DataFrame(result.history), out_paths["tables_dir"] / "final_wsi_training_history.csv")
    training_curves_figure(result.history, result.best_epoch, "Entrenamiento de ABMIL definitivo", out_paths["plots_dir"] / "final_wsi_training_curves")
    metadata = {**meta, "task": task, "trainable_parameters": train_info["n_params"]["trainable_parameters"],
                "class_balance_fit_slides": train_info["class_balance_fit_slides"], "tables": info, "history": result.history,
                "roundtrip_max_abs_logit_diff": diff, "fit_patients": split["fit_patients"], "val_patients": split["val_patients"],
                "fit_slide_ids": fit_slides["slide_id"].tolist(),
                "note": "La validación se utilizó para elegir la época (AUROC por paciente), de modo que sus métricas son optimistas. El "
                        "rendimiento honesto es el del conjunto de prueba independiente (script 07)."}
    meta_path = model_dir / f"{name}_final_model_metadata.json"
    write_json_atomic(metadata, meta_path)
    write_json_atomic({k: v for k, v in metadata.items() if k not in ("fit_patients", "val_patients", "fit_slide_ids")},
                      out_paths["metrics_dir"] / "final_wsi_summary.json")
    write_manifest(model_dir, [ckpt, meta_path], {"seed": seed, "task": task}, name=f"manifest_{name}_final_model.json")
    logger.info("Modelo guardado en %s (recarga con diferencia máxima de logits %.2g)", ckpt, diff)
