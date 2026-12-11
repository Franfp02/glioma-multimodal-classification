"""CLAM Multi-Branch (CLAM-MB) con interfaz compatible con ``MIL-Lab``.

MIL-Lab (``references/MIL-Lab/src/models/clam.py``) solo implementa CLAM-SB. Este módulo
porta la arquitectura original de ``references/CLAM/models/model_clam.py::CLAM_MB``
(Lu et al., Nat Biomed Eng 2021) a la API de MIL-Lab:

* Cabezal de atención con ``K = num_classes`` salidas (una rama de atención por clase).
* Un clasificador lineal independiente por clase (``classifiers[c]``: ``Linear(E, 1)``)
  aplicado al vector agregado de su propia rama.
* Pérdida por instancia: la rama ``i`` supervisa a ``instance_classifiers[i]`` con ``A[i]``
  (``subtyping=True`` añade la pérdida *out-of-class* para las clases ausentes).

Reutiliza de ``src.models.clam.CLAMSB`` (``src`` = paquete de MIL-Lab, no de este proyecto)
``inst_eval``, ``inst_eval_out``, ``forward``, ``forward_attention``, ``forward_features`` y
``compute_total_loss``. La firma de ``forward`` y su salida ``(results_dict, log_dict)`` son
idénticas a las de los demás modelos de MIL-Lab::

    results, log = model(h, label=y, loss_fn=nn.CrossEntropyLoss(), return_attention=True)
    results["logits"]  # [1, K]      results["loss"]  # L = w*L_bag + (1-w)*L_inst
    log["attention"]   # [K, M] (sin normalizar, una fila por rama de clase)
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Optional

import torch
import torch.nn as nn
from topk.svm import SmoothTop1SVM  # smooth-topk (commit pinneado en environment.yml)
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel

from src.models.clam import CLAMSB  # MIL-Lab (editable desde references/MIL-Lab)
from src.models.layers import GlobalAttention, GlobalGatedAttention, create_mlp
from src.models.mil_template import MIL

# Claves de config_wsi.yaml::aggregators.clam_mb que no son hiperparámetros del modelo.
_NON_MODEL_KEYS: frozenset[str] = frozenset({"loss"})


class DeviceAwareSmoothTop1SVM(SmoothTop1SVM):
    """``SmoothTop1SVM`` compatible con ``model.to(device)``.

    En ``smooth-topk``, ``F_s``/``F_h`` capturan el tensor ``labels`` en su construcción y solo
    ``.cuda()`` los regenera; ``.to(device)`` deja ``labels`` en el dispositivo nuevo pero las
    funciones apuntan al viejo (``RuntimeError: ... cuda:0 and cpu``). MIL-Lab lo evita con un
    ``.cuda()`` fijo en el constructor; aquí se regeneran las pérdidas en cada movimiento.
    """

    def __init__(self, n_classes: int = 2) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # silencia "Setting tau to 1.0"
            super().__init__(n_classes=n_classes)

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> "DeviceAwareSmoothTop1SVM":
        out = super()._apply(fn, *args, **kwargs)
        self.get_losses()
        return out


class CLAMMB(CLAMSB):
    """CLAM Multi-Branch (una rama de atención y un clasificador por clase).

    Args:
        in_dim: Dimensión de los embeddings de parche (1536 para H-optimus-0).
        embed_dim: Dimensión tras el MLP de embedding de instancias.
        n_fc_layers: Capas del MLP de embedding.
        dropout: Dropout del MLP y de la atención.
        gate: Atención con compuerta (tanh * sigmoid).
        attention_dim: Dimensión oculta de cada rama de atención.
        num_classes: Número de clases (= número de ramas).
        k_sample: Parches top/bottom muestreados por rama en la pérdida de instancia.
        subtyping: Activa la pérdida por instancia *out-of-class* (subtipado multiclase).
        instance_loss_fn: ``'svm'`` (SmoothTop1SVM) o ``'ce'``.
        bag_weight: Peso de la pérdida de bolsa: ``L = w*L_bag + (1-w)*L_inst``.
        n_branches: Opcional; si se indica debe ser igual a ``num_classes``.
    """

    def __init__(
        self,
        in_dim: int = 1536,
        embed_dim: int = 512,
        n_fc_layers: int = 1,
        dropout: float = 0.25,
        gate: bool = True,
        attention_dim: int = 256,
        num_classes: int = 3,
        k_sample: int = 8,
        subtyping: bool = True,
        instance_loss_fn: str = "svm",
        bag_weight: float = 0.7,
        n_branches: Optional[int] = None,
    ) -> None:
        if n_branches is not None and n_branches != num_classes:
            raise ValueError(f"CLAM-MB requiere n_branches == num_classes ({n_branches} != {num_classes})")
        # Se omite CLAMSB.__init__ (crearía el cabezal single-branch y forzaría .cuda()).
        MIL.__init__(self, in_dim=in_dim, embed_dim=embed_dim, num_classes=num_classes)

        self.k_sample = k_sample
        self.subtyping = subtyping
        self.bag_weight = bag_weight

        self.patch_embed = create_mlp(
            in_dim=in_dim,
            hid_dims=[embed_dim] * (n_fc_layers - 1),
            dropout=dropout,
            out_dim=embed_dim,
            end_with_fc=False,
        )
        attn_func = GlobalGatedAttention if gate else GlobalAttention
        # K salidas implican K ramas de atención sobre las mismas instancias embebidas.
        self.global_attn = attn_func(L=embed_dim, D=attention_dim, dropout=dropout, num_classes=num_classes)
        # Un clasificador independiente por clase, aplicado al vector de su rama.
        self.classifiers = nn.ModuleList([nn.Linear(embed_dim, 1) for _ in range(num_classes)])
        self.instance_classifiers = nn.ModuleList([nn.Linear(embed_dim, 2) for _ in range(num_classes)])

        if instance_loss_fn == "svm":
            # Sin .cuda() fijo: se mueve con model.to(device) como cualquier submódulo.
            self.instance_loss_fn = DeviceAwareSmoothTop1SVM(n_classes=2)
        elif instance_loss_fn == "ce":
            self.instance_loss_fn = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"instance_loss_fn debe ser 'svm' o 'ce', recibido: {instance_loss_fn!r}")
        self.initialize_weights()

    @classmethod
    def from_config(cls, cfg: dict[str, Any], num_classes: int) -> "CLAMMB":
        """Instancia desde ``config_wsi.yaml::aggregators.clam_mb`` (ignora claves no-modelo)."""
        kwargs = {k: v for k, v in cfg.items() if k not in _NON_MODEL_KEYS}
        return cls(num_classes=num_classes, **kwargs)

    def initialize_classifier(self, num_classes: Optional[int] = None) -> None:
        """Reinicializa los K clasificadores binarios de bolsa."""
        num_classes = num_classes or self.num_classes
        self.classifiers = nn.ModuleList([nn.Linear(self.embed_dim, 1) for _ in range(num_classes)])
        for clf in self.classifiers:
            nn.init.kaiming_uniform_(clf.weight, nonlinearity="relu")
            nn.init.zeros_(clf.bias)

    def forward_head(self, h: torch.Tensor) -> torch.Tensor:
        """Logits por clase a partir de los vectores de rama.

        Args:
            h: Vectores agregados por rama, ``[K, E]``.

        Returns:
            Logits ``[1, K]`` (la clase ``c`` solo depende de su rama ``h[c]``).
        """
        return torch.cat([self.classifiers[c](h[c]) for c in range(self.num_classes)]).unsqueeze(0)

    def forward_instance_heads(
        self, h: torch.Tensor, attention_scores: torch.Tensor, label: Optional[torch.LongTensor] = None
    ) -> Optional[torch.Tensor]:
        """Pérdida por instancia usando la rama de atención ``A[i]`` de cada clase ``i``.

        Args:
            h: Instancias embebidas ``[M, E]``.
            attention_scores: Atención sin normalizar ``[K, M]``.
            label: Etiqueta de la bolsa ``[1]``.

        Returns:
            Pérdida de instancia (escalar) o ``None`` si no hay etiqueta.
        """
        if label is None:
            return None
        inst_labels = nn.functional.one_hot(label, num_classes=self.num_classes).squeeze(0)
        total = 0.0
        for i, classifier in enumerate(self.instance_classifiers):
            if inst_labels[i].item() == 1:  # bolsa de la clase i: top-k vs bottom-k de la rama i
                loss, _, _ = self.inst_eval(attention_scores[i], h, classifier)
            elif self.subtyping:  # clase ausente: top-k de la rama i son negativos
                loss, _, _ = self.inst_eval_out(attention_scores[i], h, classifier)
            else:
                continue
            total = total + loss
        if self.subtyping:
            total = total / self.num_classes
        return total if torch.is_tensor(total) else None

    @staticmethod
    def pool_branch_features(slide_feats: torch.Tensor) -> torch.Tensor:
        """Reduce los vectores de rama ``[K, E]`` a un embedding de slide ``[1, E]`` (media).

        Útil para obtener un vector de rama por lámina (embedding de slide).
        """
        return slide_feats.mean(dim=0, keepdim=True)


class CLAMMBConfig(PretrainedConfig):
    """Configuración HF de :class:`CLAMMBModel` (mismos campos que ``CLAMConfig`` + ``n_branches``)."""

    model_type = "clam_mb"

    def __init__(
        self,
        gate: bool = True,
        in_dim: int = 1536,
        num_classes: int = 3,
        embed_dim: int = 512,
        attention_dim: int = 256,
        n_fc_layers: int = 1,
        dropout: float = 0.25,
        k_sample: int = 8,
        subtyping: bool = True,
        instance_loss_fn: str = "svm",
        bag_weight: float = 0.7,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.gate = gate
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.attention_dim = attention_dim
        self.n_fc_layers = n_fc_layers
        self.dropout = dropout
        self.k_sample = k_sample
        self.subtyping = subtyping
        self.instance_loss_fn = instance_loss_fn
        self.bag_weight = bag_weight


class CLAMMBModel(PreTrainedModel):
    """Wrapper ``PreTrainedModel`` de :class:`CLAMMB` (misma estructura que ``CLAMModel``)."""

    config_class = CLAMMBConfig

    def __init__(self, config: CLAMMBConfig, **kwargs: Any) -> None:
        self.config = config
        for key, value in kwargs.items():
            setattr(config, key, value)
        super().__init__(config)
        self.model = CLAMMB(
            in_dim=config.in_dim,
            embed_dim=config.embed_dim,
            n_fc_layers=config.n_fc_layers,
            dropout=config.dropout,
            gate=config.gate,
            attention_dim=config.attention_dim,
            num_classes=config.num_classes,
            k_sample=config.k_sample,
            subtyping=config.subtyping,
            instance_loss_fn=config.instance_loss_fn,
            bag_weight=config.bag_weight,
        )
        self.forward = self.model.forward
        self.forward_attention = self.model.forward_attention
        self.forward_features = self.model.forward_features
        self.forward_head = self.model.forward_head
        self.initialize_classifier = self.model.initialize_classifier


AutoConfig.register(CLAMMBConfig.model_type, CLAMMBConfig)
AutoModel.register(CLAMMBConfig, CLAMMBModel)
