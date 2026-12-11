"""Entrenamiento a nivel de lámina y evaluación a nivel de paciente de un agregador MIL (con *early stopping*).

* **Entrenamiento:** una lámina (bolsa) por paso (``batch_size = 1``), ``AdamW`` (``lr`` 1e-4, ``weight_decay`` 1e-5, betas
  (0.9, 0.999), ``eps`` 1e-8) y la pérdida propia de cada agregador (``forward_bag``).
* **Evaluación:** las probabilidades por lámina (``softmax`` de los logits) se promedian por paciente,
  ``y_paciente = (1/P) * sum_p y_WSI_p``, y todas las métricas se calculan sobre esas probabilidades agregadas.
* **Early stopping** sobre la validación interna (15 % de pacientes), con la MISMA regla en el torneo y en el modelo definitivo (06b):
  se monitoriza el AUROC Macro OvR agregado por paciente (``mode: max``). Una época *mejora* si su AUROC supera el mejor en más de
  ``tolerance``; si queda dentro de ``±tolerance`` (empate técnico) mejora solo si baja la pérdida de validación (desempate). Se
  detiene tras ``patience`` épocas sin mejora (o ``max_epochs``) y se restauran los pesos de la mejor época.
* **Determinismo:** en inferencia se reinicializa el ``random`` de Python por lámina (DTFD-MIL baraja parches con él) y se
  restaura el estado del RNG global al terminar, para no alterar la secuencia de entrenamiento.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from glioma.evaluation.classification_metrics import macro_ovr_metrics
from glioma.models.mil_factory import forward_bag, reseed_python_random, slide_seed

logger = logging.getLogger(__name__)


@dataclass
class TrainSettings:
    """Hiperparámetros de la sección ``training`` de ``config_wsi.yaml`` (optimizador y criterio de parada)."""

    lr: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float
    patience: int
    max_epochs: int
    tolerance: float

    @classmethod
    def from_config(cls, training: dict[str, Any]) -> "TrainSettings":
        """Construye los ajustes desde la sección ``training`` del YAML (compartida por el torneo y el modelo definitivo).

        Raises:
            ValueError: Si ``training.early_stopping.metric`` no es ``auroc_macro_ovr``.
        """
        opt, stop = training["optimizer"], training["early_stopping"]
        if stop["metric"] != "auroc_macro_ovr":
            raise ValueError(f"early_stopping.metric debe ser 'auroc_macro_ovr', no {stop['metric']!r}")
        return cls(float(opt["lr"]), float(opt["weight_decay"]), tuple(opt["betas"]), float(opt["eps"]),
                   int(stop["patience"]), int(stop["max_epochs"]), float(stop["auroc_tolerance"]))


@dataclass
class FitResult:
    """Resultado del ajuste: historia por época y mejor época (los pesos ya están restaurados en el modelo)."""

    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_auroc: float = float("nan")
    best_val_loss: float = float("nan")
    stopped_epoch: int = 0


def aggregate_patients(table: pd.DataFrame, slide_proba: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Promedia las probabilidades de las ``P >= 1`` láminas de cada paciente.

    Args:
        table: Tabla de láminas (filas alineadas con ``slide_proba``) con ``patient_id`` y ``label``.
        slide_proba: Probabilidades por lámina ``[n_láminas, n_clases]``.

    Returns:
        ``(patient_ids ordenados, etiquetas enteras, probabilidades agregadas [n_pacientes, n_clases])``.
    """
    frame = pd.DataFrame(slide_proba, index=table["patient_id"].to_numpy())
    mean = frame.groupby(level=0, sort=True).mean()
    labels = table.groupby("patient_id", sort=True)["label"].first().reindex(mean.index)
    return mean.index.tolist(), labels.to_numpy(dtype=int), mean.to_numpy()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, table: pd.DataFrame, device: torch.device, loss_fn: nn.Module,
             base_seed: int) -> tuple[np.ndarray, float]:
    """Probabilidades por lámina (en el orden de ``table``) y pérdida media de las láminas del dataloader."""
    model.eval()
    python_state = random.getstate()
    proba = np.zeros((len(table), model.num_classes), dtype=np.float64)
    losses = []
    for features, label, index in loader:
        position = int(index[0])
        reseed_python_random(slide_seed(base_seed, table["slide_id"].iloc[position]))
        logits, loss = forward_bag(model, features.to(device, non_blocking=True).float(), label.to(device), loss_fn)
        proba[position] = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
        losses.append(float(loss))
    random.setstate(python_state)
    return proba, float(np.mean(losses))


def is_improvement(auroc: float, val_loss: float, best_auroc: float, best_loss: float, tolerance: float) -> bool:
    """Regla de mejora de una época: AUROC mayor en más de ``tolerance`` o empate técnico (``±tolerance``) con menor pérdida."""
    if np.isnan(best_auroc):
        return True
    if auroc > best_auroc + tolerance:
        return True
    return abs(auroc - best_auroc) <= tolerance and val_loss < best_loss


def make_optimizer(model: nn.Module, settings: TrainSettings) -> torch.optim.Optimizer:
    """``AdamW`` con los hiperparámetros de la sección ``training.optimizer`` de ``config_wsi.yaml`` (común al torneo y al ajuste final)."""
    return torch.optim.AdamW(model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay, betas=settings.betas,
                             eps=settings.eps)


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, loss_fn: nn.Module, device: torch.device,
                progress: str = "") -> list[float]:
    """Una época de entrenamiento (una lámina por paso); devuelve la pérdida de cada paso. ``progress`` activa una barra ``tqdm``."""
    model.train()
    losses: list[float] = []
    iterator = tqdm(loader, desc=progress, unit="lámina", leave=False, dynamic_ncols=True) if progress else loader
    for features, label, _ in iterator:
        optimizer.zero_grad(set_to_none=True)
        _, loss = forward_bag(model, features.to(device, non_blocking=True).float(), label.to(device), loss_fn)
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
        if progress:
            iterator.set_postfix(pérdida=f"{np.mean(losses):.4f}")
    return losses


def fit(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, val_table: pd.DataFrame, settings: TrainSettings,
        device: torch.device, base_seed: int, tag: str = "", show_progress: bool = False) -> FitResult:
    """Entrena con *early stopping* y deja en ``model`` los pesos de la mejor época de validación.

    ``show_progress`` activa una barra ``tqdm`` por época de entrenamiento (el torneo no la usa). Los *loaders* devuelven
    ``(características, etiqueta, posición)``.
    """
    loss_fn = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, settings)
    result, best_state, wait = FitResult(), None, 0
    for epoch in range(1, settings.max_epochs + 1):
        start = time.perf_counter()
        train_losses = train_epoch(model, train_loader, optimizer, loss_fn, device, progress=f"{tag} época {epoch}" if show_progress else "")
        slide_proba, val_loss = evaluate(model, val_loader, val_table, device, loss_fn, base_seed)
        _, y_val, p_val = aggregate_patients(val_table, slide_proba)
        auroc = macro_ovr_metrics(y_val, p_val)["auroc"]
        improved = is_improvement(auroc, val_loss, result.best_val_auroc, result.best_val_loss, settings.tolerance)
        if improved:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            result.best_epoch, result.best_val_loss = epoch, val_loss
            result.best_val_auroc = auroc if np.isnan(result.best_val_auroc) else max(auroc, result.best_val_auroc)
            wait = 0
        else:
            wait += 1
        result.history.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss,
                               "val_auroc": float(auroc), "improved": bool(improved), "seconds": time.perf_counter() - start})
        logger.info("%s época %3d | pérdida train %.4f | val %.4f | AUROC val (paciente) %.4f%s | %.0f s", tag, epoch,
                    result.history[-1]["train_loss"], val_loss, auroc, " *" if improved else "", result.history[-1]["seconds"])
        result.stopped_epoch = epoch
        if wait >= settings.patience:
            break
    model.load_state_dict(best_state)
    return result


def predict_slides_and_patients(model: nn.Module, loader: DataLoader, table: pd.DataFrame, device: torch.device, base_seed: int
                                ) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray, float]:
    """Inferencia final: ``(prob. por lámina, pacientes, etiquetas, prob. por paciente, pérdida media)``."""
    slide_proba, loss = evaluate(model, loader, table, device, nn.CrossEntropyLoss(), base_seed)
    patients, y, proba = aggregate_patients(table, slide_proba)
    return slide_proba, patients, y, proba, loss


def class_names_to_ids(names: Sequence[str], classes: Sequence[str]) -> list[int]:
    """Etiquetas enteras (posición en ``classes``) de una secuencia de nombres de clase."""
    index = {c: i for i, c in enumerate(classes)}
    return [index[n] for n in names]
