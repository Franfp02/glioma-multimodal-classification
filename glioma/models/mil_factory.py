"""Instanciación unificada de los 4 agregadores MIL del torneo WSI, con inicialización idéntica y determinismo en inferencia.

* **ABMIL**, **CLAM-SB** y **DTFD-MIL** (clase ``DFTD`` de MIL-Lab, destilación ``AFS``) vienen de ``references/MIL-Lab``
  (paquete ``src`` de MIL-Lab); **CLAM-MB** es local (``glioma.models.clam_mb.CLAMMB``).
* ``CLAMSB`` de MIL-Lab crea su pérdida SVM con ``SmoothTop1SVM(...).cuda()`` (falla sin CUDA y fija ``cuda:0``);
  :class:`CLAMSBDevice` la sustituye por la versión que usa ``model.to(device)``.
* **DTFD-MIL (normalización de la atención):** ``DFTD`` de MIL-Lab usa los *scores* de ``GlobalGatedAttention`` sin normalizar
  (sin softmax sobre las instancias) tanto en la atención de la capa 1 (pseudo-bolsas) como en la de la capa 2, así que el
  vector de bolsa es una suma con escala ``O(K_n)`` y con H-optimus-0 la pérdida explota (~10^3, AUROC de validación ~0.6 en
  el benchmark). El DTFD-MIL original (Zhang et al., CVPR 2022) aplica ``softmax`` sobre las instancias en ambas capas;
  :class:`DFTDNormalized` restituye esa normalización sin modificar ``references/MIL-Lab``.
* **Inicialización común:** todas las capas ``nn.Linear`` de los 4 modelos se reinicializan con Xavier/Glorot uniforme y
  sesgo cero (MIL-Lab usa Kaiming por defecto), de modo que la comparación no depende de la estrategia de inicialización.
* **Determinismo de DTFD-MIL:** ``DFTD.forward_features`` baraja los índices de parches con ``random.shuffle`` (RNG global de
  Python) para formar las pseudo-bolsas. En entrenamiento usa el RNG global inicializado; en inferencia se reinicializa Python
  ``random`` con :func:`slide_seed` antes de cada lámina, de modo que las probabilidades no dependen del orden de evaluación.
"""

from __future__ import annotations

import random
import zlib
from typing import Any

import torch
import torch.nn as nn
from src.models.abmil import ABMIL  # MIL-Lab (editable desde references/MIL-Lab)
from src.models.clam import CLAMSB
from src.models.dftd import DFTD

from glioma.models.clam_mb import CLAMMB, DeviceAwareSmoothTop1SVM

AGGREGATORS: tuple[str, ...] = ("abmil", "clam_sb", "clam_mb", "dtfd_mil")
DISPLAY_NAMES: dict[str, str] = {"abmil": "ABMIL", "clam_sb": "CLAM-SB", "clam_mb": "CLAM-MB", "dtfd_mil": "DTFD-MIL"}
_NON_MODEL_KEYS: frozenset[str] = frozenset({"loss"})                # `loss` documenta la pérdida, no es un argumento


class CLAMSBDevice(CLAMSB):
    """``CLAMSB`` de MIL-Lab sin el ``.cuda()`` fijo de la pérdida de instancia (``DeviceAwareSmoothTop1SVM``)."""

    def __init__(self, instance_loss_fn: str = "svm", **kwargs: Any) -> None:
        if instance_loss_fn not in ("svm", "ce"):
            raise ValueError(f"instance_loss_fn debe ser 'svm' o 'ce', recibido: {instance_loss_fn!r}")
        super().__init__(instance_loss_fn="ce", **kwargs)
        if instance_loss_fn == "svm":
            self.instance_loss_fn = DeviceAwareSmoothTop1SVM(n_classes=2)


class _InstanceSoftmax(nn.Module):
    """Envuelve una atención ``[N, 1]`` y normaliza sus *scores* con ``softmax`` sobre las instancias (dim 0)."""

    def __init__(self, attention: nn.Module) -> None:
        super().__init__()
        self.attention = attention

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``softmax_n(attention(x))`` con la misma forma que la atención original."""
        return torch.softmax(self.attention(x), dim=0)


class DFTDNormalized(DFTD):
    """``DFTD`` de MIL-Lab con atención normalizada por ``softmax`` en las dos capas (como el DTFD-MIL original)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attention = _InstanceSoftmax(self.attention)
        self.attCls.global_attn = _InstanceSoftmax(self.attCls.global_attn)


def init_xavier_uniform(model: nn.Module) -> nn.Module:
    """Xavier/Glorot uniforme en los pesos de todas las ``nn.Linear`` y sesgos a cero (idéntico en los 4 agregadores)."""
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return model


def build_aggregator(name: str, cfg: dict[str, Any], num_classes: int) -> nn.Module:
    """Instancia el agregador ``name`` desde la sección ``aggregators`` de ``config_wsi.yaml`` con inicialización Xavier.

    Args:
        name: Una de :data:`AGGREGATORS`.
        cfg: Diccionario ``aggregators`` completo del YAML.
        num_classes: Número de clases moleculares (3).
    """
    if name not in AGGREGATORS:
        raise ValueError(f"Agregador desconocido '{name}'; opciones {AGGREGATORS}")
    kwargs = {k: v for k, v in cfg[name].items() if k not in _NON_MODEL_KEYS}
    if name == "abmil":
        model: nn.Module = ABMIL(num_classes=num_classes, **kwargs)
    elif name == "clam_sb":
        model = CLAMSBDevice(num_classes=num_classes, **kwargs)
    elif name == "clam_mb":
        model = CLAMMB(num_classes=num_classes, **kwargs)
    else:
        model = DFTDNormalized(num_classes=num_classes, **kwargs)
    return init_xavier_uniform(model)


def slide_seed(base_seed: int, slide_id: str) -> int:
    """Semilla determinista por lámina (``crc32`` del ``slide_id`` combinado con la semilla base)."""
    return (int(base_seed) * 1_000_003 + zlib.crc32(slide_id.encode("utf-8"))) % 2**31


def reseed_python_random(seed: int) -> None:
    """Reinstancia el ``random`` global de Python (usado por DTFD-MIL para formar pseudo-bolsas)."""
    random.seed(seed)


def forward_bag(model: nn.Module, features: torch.Tensor, label: torch.Tensor, loss_fn: nn.Module
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Paso de una bolsa ``[1, K_n, D]``; devuelve ``(logits [1, C], pérdida total del agregador)``.

    La pérdida total incluye, según el modelo, el término de instancia (CLAM, ponderación ``bag_weight``) o el de
    pseudo-bolsas (DTFD-MIL). Las probabilidades se obtienen luego con ``softmax(logits)``.
    """
    results, _ = model(features, label=label, loss_fn=loss_fn)
    return results["logits"], results["loss"]
