"""Conteo de parámetros de modelos PyTorch."""

from __future__ import annotations

from typing import TypedDict

import torch.nn as nn


class ParameterCount(TypedDict):
    """Resultado de :func:`count_parameters`."""

    total_parameters: int
    trainable_parameters: int
    non_trainable_parameters: int


def count_parameters(model: nn.Module) -> ParameterCount:
    """Cuenta parámetros totales, entrenables y congelados de un modelo.

    ``model.parameters()`` deduplica parámetros compartidos (weight tying), por lo que cada
    tensor se cuenta una sola vez. Los *buffers* (p. ej. estadísticas de BatchNorm) no son
    parámetros y no se incluyen.

    Args:
        model: Cualquier ``torch.nn.Module``.

    Returns:
        Diccionario con ``total_parameters``, ``trainable_parameters`` y
        ``non_trainable_parameters``.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "non_trainable_parameters": total - trainable,
    }


def format_parameter_count(count: int) -> str:
    """Formatea un conteo (por ejemplo, ``1_234_567`` produce ``'1.23M'``)."""
    for unit, scale in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if count >= scale:
            return f"{count / scale:.2f}{unit}"
    return str(count)
