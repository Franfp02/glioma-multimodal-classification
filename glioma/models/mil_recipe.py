"""Preparación común del entrenamiento de un agregador MIL, compartida por el torneo y por el ajuste definitivo.

La función :func:`prepare_training` fija la semilla antes de construir el modelo, evalúa el desbalance de clases a nivel de
lámina, elige entre muestreo ponderado y aleatorio, y crea los *loaders* de entrenamiento y validación. El orden de las
operaciones se mantiene idéntico en ambos flujos, de modo que las mismas semillas producen el mismo orden de láminas y la
misma inicialización (Xavier). El ajuste del modelo se delega después en :func:`glioma.models.mil_training.fit`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler

from glioma.data.wsi_bags import SlideBagDataset, balance_report, make_loader, weighted_sampler
from glioma.models.mil_factory import build_aggregator
from glioma.utils.count_parameters import count_parameters
from glioma.utils.reproducibility import make_generator, set_global_seed


@dataclass
class PreparedTraining:
    """Modelo inicializado, *loaders* y decisiones de balanceo de un entrenamiento MIL.

    Attributes:
        model: Agregador con la inicialización de la semilla indicada, ya en el dispositivo de entrenamiento.
        train_loader: *Loader* de las láminas de ajuste (muestreo ponderado o aleatorio).
        val_loader: *Loader* de las láminas de validación interna, que solo controlan la parada temprana.
        weighted_sampling: Si se ha utilizado ``WeightedRandomSampler``.
        balance: Informe de desbalance de clases de las láminas de ajuste.
        params: Recuento de parámetros del modelo.
    """

    model: nn.Module
    train_loader: DataLoader
    val_loader: DataLoader
    weighted_sampling: bool
    balance: dict[str, Any]
    params: dict[str, int]


def prepare_training(name: str, fit_table: pd.DataFrame, val_table: pd.DataFrame, wsi_cfg: dict[str, Any], n_classes: int,
                     device: torch.device, seed: int) -> PreparedTraining:
    """Construye el modelo y los *loaders* de un entrenamiento MIL con el protocolo común.

    Args:
        name: Agregador (``abmil``, ``clam_sb``, ``clam_mb`` o ``dtfd_mil``).
        fit_table: Láminas de los pacientes de ajuste.
        val_table: Láminas de los pacientes de validación interna.
        wsi_cfg: Configuración de ``config_wsi.yaml``.
        n_classes: Número de clases.
        device: Dispositivo de entrenamiento.
        seed: Semilla de la partición o del ajuste definitivo.
    """
    with warnings.catch_warnings():  # el aviso de PYTHONHASHSEED solo se refiere al arranque del proceso
        warnings.simplefilter("ignore", UserWarning)
        set_global_seed(seed, verbose=False)
    model = build_aggregator(name, wsi_cfg["aggregators"], n_classes).to(device)
    balancing = wsi_cfg["mil_tournament"]["class_balancing"]
    balance = balance_report(fit_table["label"], n_classes, balancing["imbalance_ratio_threshold"])
    train_set = SlideBagDataset(fit_table)
    use_sampler = bool(balance["weighted_sampling"] and balancing["strategy"] == "weighted_sampler")
    sampler = (weighted_sampler(fit_table["label"], n_classes, seed) if use_sampler
               else RandomSampler(train_set, generator=make_generator(seed)))
    return PreparedTraining(model, make_loader(train_set, wsi_cfg["dataloader"], sampler=sampler, seed=seed),
                            make_loader(SlideBagDataset(val_table), wsi_cfg["dataloader"], seed=seed), use_sampler, balance,
                            count_parameters(model))
