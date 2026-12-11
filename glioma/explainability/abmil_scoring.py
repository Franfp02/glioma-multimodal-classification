"""Puntuación por parche del ABMIL definitivo: atención (ECDF global) y Grad-CAM multiclase (Eqs. 8-9 de DTFD-MIL anclado a la lámina).

FASE A (:func:`calibrate_global`, bolsa de referencia sin solapamiento, ``K_global`` embeddings):
``h_i = patch_embed(h_raw_i)``; ``u_i = w^T (tanh(V1 h_i) * sigm(V2 h_i))`` (``forward_attention``); ``a_i = exp(u_i) / Z_global``;
``h^_i = a_i K_global h_i``; ``s = classifier(F)`` con ``F = mean_i h^_i = sum_i a_i h_i``; ``beta_{d,c} = mean_i d s_c / d h^_{i,d}``.
Se congelan ``K_global``, ``log Z_global``, la ECDF ordenada de ``u`` y ``beta``.

FASE B (:func:`project_patches`, ``M`` parches solapados, SIN recalcular softmax ni K): ``q_m`` = cuantil de ``u_m`` en la ECDF global;
``a_m = exp(u_m - log Z_global)``; ``h^_m = a_m K_global h_m``; ``L_m^c = sum_d beta_{d,c} h^_{m,d}``; ``p_m = softmax_c(L_m)``.
Con cabeza lineal ``beta = W^T / K_global`` y ``L_m^c = a_m (W_c . h_m)``: el valor neutro es ``1/C`` (``a_m -> 0``).

ESCALA VISUAL (no altera la formulación): ``delta_global = max(percentile_q(max_c |p_i^c - 1/C|), floor)`` sobre los ``K_global`` parches de
referencia (:func:`gradcam_delta`); el renderizado la usa para fijar ``TwoSlopeNorm(1/C - delta, 1/C, 1/C + delta)`` y ``tau``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GlobalCalibration:
    """Constantes congeladas de la lámina (FASE A)."""

    k_global: int
    log_z: float
    ecdf: np.ndarray
    beta: np.ndarray
    slide_probs: np.ndarray
    pred_class: int
    classes: tuple[str, ...]
    delta_global: float = 0.0

    @property
    def n_classes(self) -> int:
        """Número de clases ``C``."""
        return int(self.beta.shape[1])


def _to_tensor(features: np.ndarray, device: torch.device) -> torch.Tensor:
    """``float32 [N, D]`` en ``device`` (copia: el ``mmap`` de los ``.npy`` es de solo lectura)."""
    if features.ndim != 2:
        raise ValueError(f"Los embeddings deben ser [N, D], no {features.shape}")
    return torch.from_numpy(np.array(features, dtype=np.float32)).to(device)


def _project(model: nn.Module, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(h [N, D], u [N])``: latentes tras ``patch_embed`` y logits crudos de atención de ABMIL (``forward_attention``)."""
    h, logits = model.forward_attention(raw.unsqueeze(0), attn_only=False)
    return h.squeeze(0), logits.reshape(-1)


def gradcam_delta(p_reference: np.ndarray, percentile: float = 99.0, floor: float = 1e-4) -> float:
    """``max(percentile_q(max_c |p_i^c - 1/C|), floor)`` sobre las probabilidades Grad-CAM ``[K, C]`` de la bolsa de referencia.

    Raises:
        ValueError: Si ``p_reference`` no es ``[K, C]`` no vacío, ``percentile`` no está en ``(0, 100]`` o ``floor <= 0``.
    """
    if p_reference.ndim != 2 or p_reference.shape[0] < 1 or not 0.0 < percentile <= 100.0 or floor <= 0.0:
        raise ValueError(f"p_reference {p_reference.shape}, percentile={percentile} o floor={floor} inválidos")
    deviation = np.abs(p_reference.astype(np.float64) - 1.0 / p_reference.shape[1]).max(axis=1)
    return float(max(np.percentile(deviation, percentile), floor))


def calibrate_global(model: nn.Module, reference: np.ndarray, classes: Sequence[str], delta_percentile: float = 99.0,
                     delta_floor: float = 1e-4, chunk_size: int = 8192) -> GlobalCalibration:
    """FASE A sobre los embeddings de referencia (``overlap = 0``). El modelo debe estar en ``eval()``.

    Además de las constantes congeladas calcula ``delta_global`` (:func:`gradcam_delta`) puntuando la propia bolsa de referencia con la
    FASE B (misma fórmula que la FASE A: ``a_i = softmax(u)_i``), solo para la escala del colormap.

    Raises:
        ValueError: Si el modelo está en ``train()`` (dropout activo), la bolsa está vacía o ``C`` no coincide con ``classes``.
    """
    if model.training:
        raise ValueError("El modelo debe estar en eval(): con dropout activo las puntuaciones no son deterministas")
    if reference.shape[0] < 1:
        raise ValueError("La bolsa de referencia está vacía")
    device = next(model.parameters()).device
    raw = _to_tensor(reference, device)
    k = raw.shape[0]
    with torch.no_grad():
        h, u = _project(model, raw)
        attention = torch.softmax(u, dim=0)
        log_z = float(torch.logsumexp(u, dim=0))
        probs = torch.softmax(model.forward_head((attention.unsqueeze(1) * h).sum(0, keepdim=True)), dim=-1).squeeze(0)
    if probs.shape[0] != len(classes):
        raise ValueError(f"El modelo devuelve {probs.shape[0]} clases y se declararon {len(classes)}")
    h_hat = (attention * k).unsqueeze(1).detach() * h.detach()
    h_hat.requires_grad_(True)
    logits = model.forward_head(h_hat.mean(dim=0, keepdim=True)).squeeze(0)        # F = (1/K) sum_i h^_i
    columns = [torch.autograd.grad(logits[c], h_hat, retain_graph=c < logits.shape[0] - 1)[0].mean(dim=0) for c in range(logits.shape[0])]
    beta = torch.stack(columns, dim=1).detach().cpu().numpy().astype(np.float64)    # [D, C]
    calibration = GlobalCalibration(k, log_z, np.sort(u.detach().cpu().numpy().astype(np.float64)), beta, probs.cpu().numpy().astype(np.float64),
                                    int(probs.argmax()), tuple(classes))
    p_reference = project_patches(model, calibration, reference, chunk_size)[2]
    calibration = replace(calibration, delta_global=gradcam_delta(p_reference, delta_percentile, delta_floor))
    logger.info("Calibración global | K=%d | log Z=%.4f | u in [%.3f, %.3f] | probs %s -> %s | delta_global=%.6f (p%g)", k, log_z, calibration.ecdf[0],
                calibration.ecdf[-1], np.round(calibration.slide_probs, 4).tolist(), classes[calibration.pred_class], calibration.delta_global,
                delta_percentile)
    return calibration


def ecdf_quantile(u: np.ndarray, ecdf: np.ndarray) -> np.ndarray:
    """Cuantil en ``[0, 1]`` de ``u`` por interpolación lineal sobre la ECDF global ordenada (fuera de rango: 0 o 1)."""
    positions = np.linspace(0.0, 1.0, len(ecdf)) if len(ecdf) > 1 else np.array([0.5])
    return np.interp(np.asarray(u, dtype=np.float64), ecdf, positions).astype(np.float32)


def project_patches(model: nn.Module, calibration: GlobalCalibration, features: np.ndarray, chunk_size: int = 8192
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """FASE B: ``(u [M], q [M], p [M, C])`` de los parches ``features`` con las constantes globales congeladas (por bloques, sin gradiente).

    Raises:
        ValueError: Si el modelo está en ``train()``, ``chunk_size < 1`` o ``features`` no es ``[M, D]``.
    """
    if model.training or chunk_size < 1:
        raise ValueError("El modelo debe estar en eval() y chunk_size >= 1")
    device = next(model.parameters()).device
    beta = torch.from_numpy(calibration.beta).to(device=device, dtype=torch.float32)
    u_all, p_all = [], []
    with torch.no_grad():
        for start in range(0, features.shape[0], chunk_size):
            h, u = _project(model, _to_tensor(features[start:start + chunk_size], device))
            a = torch.exp(u.double() - calibration.log_z).float()                  # a_m = exp(u_m) / Z_global (Z congelado)
            h_hat = (a * calibration.k_global).unsqueeze(1) * h                    # h^_m = a_m K_global h_m
            p_all.append(torch.softmax(h_hat @ beta, dim=1).cpu().numpy())
            u_all.append(u.cpu().numpy())
    u_np, p_np = np.concatenate(u_all).astype(np.float64), np.concatenate(p_all)
    return u_np, ecdf_quantile(u_np, calibration.ecdf), p_np


def slide_embedding(model: nn.Module, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Embedding de lámina ``z = sum_k a_k h_k`` (``[D']``, 512-D en el ABMIL definitivo) y probabilidades de clase, para una bolsa de referencia.

    ``z`` es la salida de ``forward_features`` (``patch_embed`` + pooling por atención con ``softmax`` sobre los parches), es decir, la entrada EXACTA del
    clasificador lineal final (``forward_head``). El modelo debe estar en ``eval()``; se ejecuta bajo ``torch.no_grad()``.

    Returns:
        ``(z [D'] float64, probs [C] float64)`` con ``probs = softmax(forward_head(z))``.

    Raises:
        ValueError: Si el modelo está en ``train()`` (dropout activo) o la bolsa no es ``[K, D]`` con ``K >= 1``.
    """
    if model.training:
        raise ValueError("El modelo debe estar en eval(): con dropout activo el embedding no es determinista")
    if reference.ndim != 2 or reference.shape[0] < 1:
        raise ValueError(f"La bolsa debe ser [K, D] con K >= 1, no {reference.shape}")
    device = next(model.parameters()).device
    with torch.no_grad():
        z, _ = model.forward_features(_to_tensor(reference, device).unsqueeze(0), return_attention=False)
        probs = torch.softmax(model.forward_head(z), dim=-1)
    return z.squeeze(0).cpu().numpy().astype(np.float64), probs.squeeze(0).cpu().numpy().astype(np.float64)
