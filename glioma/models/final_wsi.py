"""Entrenamiento del agregador MIL definitivo (ABMIL) con parada temprana sobre una validación interna de la cohorte de desarrollo.

El módulo reutiliza la receta del torneo (:func:`glioma.models.mil_recipe.prepare_training`) y el bucle de ajuste de
:func:`glioma.models.mil_training.fit` (``AdamW``, una lámina por paso, paciencia de 15 épocas, máximo de 100 épocas y restauración
de la mejor época). La parada es la del torneo (``training.early_stopping`` de ``config_wsi.yaml``): AUROC Macro OvR por paciente en la
validación, con la pérdida de validación solo como desempate (``auroc_tolerance``). Aquí se añaden únicamente la tabla
de láminas de la cohorte limpia (:mod:`glioma.data.final_cohort`), el reparto 85/15 compartido y congelado
(:mod:`glioma.data.final_validation`) y el guardado y la carga de los pesos.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd
import torch
import torch.nn as nn

from glioma.models.mil_factory import build_aggregator
from glioma.models.mil_recipe import prepare_training
from glioma.models.mil_training import FitResult, TrainSettings, fit
from glioma.utils.model_io import load_torch_checkpoint, save_torch_checkpoint

logger = logging.getLogger(__name__)


def train_final_aggregator(name: str, fit_table: pd.DataFrame, val_table: pd.DataFrame, wsi_cfg: dict[str, Any], classes: Sequence[str],
                           device: torch.device, seed: int, max_epochs: Optional[int] = None, progress: bool = True
                           ) -> tuple[nn.Module, FitResult, dict[str, Any]]:
    """Entrena ``name`` con ``fit_table`` y controla la parada con ``val_table`` (misma receta que cada partición del torneo).

    Args:
        fit_table: Láminas de los pacientes de entrenamiento interno (85 %, 452 pacientes).
        val_table: Láminas de los pacientes de validación interna (15 %, 80 pacientes); solo controlan la parada (AUROC por paciente, desempate por pérdida).
        max_epochs: Anula ``training.early_stopping.max_epochs`` (solo pruebas).

    Returns:
        ``(modelo con los pesos de la mejor época, FitResult, información de balanceo y parámetros)``.
    """
    prep = prepare_training(name, fit_table, val_table, wsi_cfg, len(classes), device, seed)
    settings = TrainSettings.from_config(wsi_cfg["training"])
    if max_epochs is not None:
        settings = replace(settings, max_epochs=int(max_epochs))
    result = fit(prep.model, prep.train_loader, prep.val_loader, val_table, settings, device, seed, f"[{name}|final]",
                 show_progress=progress)
    info = {"class_balance_fit_slides": prep.balance, "weighted_sampling": prep.weighted_sampling, "n_params": prep.params,
            "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(settings).items()}}
    return prep.model, result, info


def save_final_model(model: nn.Module, path: Path, meta: dict[str, Any]) -> Path:
    """Guarda los PESOS (``state_dict``) y los metadatos primitivos (arquitectura, clases, semilla, épocas) en ``path``."""
    return save_torch_checkpoint(model.state_dict(), meta, path)


def load_final_model(path: Path, device: Optional[torch.device] = None) -> nn.Module:
    """Reconstruye el agregador con ``build_aggregator`` desde la configuración guardada, carga los pesos y pasa a ``eval()``."""
    ckpt = load_torch_checkpoint(path)
    meta = ckpt["meta"]
    model = build_aggregator(meta["aggregator"], {meta["aggregator"]: meta["aggregator_config"]}, len(meta["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device or torch.device("cpu")).eval()
