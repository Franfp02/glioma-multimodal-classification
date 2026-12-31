"""CLAM de atención multi-rama (CLAM-MB) para clasificación débilmente supervisada de láminas.

Implementación propia a partir de la descripción del método en Lu, M. Y. et al. (2021),
*Data-efficient and weakly supervised computational pathology on whole-slide images*,
Nature Biomedical Engineering 5, 555-570 (https://doi.org/10.1038/s41551-020-00682-w).

Para una bolsa de ``M`` parches ``z_k`` y ``K`` clases mutuamente excluyentes:

* Embedding:           ``h_k = ReLU(W_1 z_k)``
* Atención con puerta: ``s_{m,k} = w_m^T (tanh(V h_k) * sigmoid(U h_k))``; ``V`` y ``U`` se
  comparten entre clases y cada clase ``m`` tiene su vector ``w_m``.
* Pesos:               ``a_{m,k} = softmax_k(s_{m,k})``
* Vector de lámina:    ``g_m = sum_k a_{m,k} h_k``
* Logit de clase:      ``l_m = c_m^T g_m`` (un clasificador lineal por clase)
* Agrupamiento de instancias: en la rama de la clase verdadera, los ``B`` parches de mayor
  atención reciben la pseudo-etiqueta 1 y los ``B`` de menor atención la 0; en las demás ramas
  (subtipado), los ``B`` de mayor atención reciben la 0. Pérdida *smooth top-1 SVM*
  (Berrada et al., 2018) promediada entre ramas.
* Pérdida total:       ``L = c * L_slide + (1 - c) * L_patch``

Particularidad de este proyecto: la capa de embedding única no lleva *dropout* (solo lo llevan
las ramas de atención). Los pesos se inicializan con He uniforme y sesgo cero; el módulo constructor común
``glioma.models.mil_factory`` los reinicializa después con Xavier, igual que en el resto de
agregadores.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Optional

import torch
import torch.nn as nn
from topk.svm import SmoothTop1SVM  # smooth-topk (commit fijado en environment.yml)

# Claves de config_wsi.yaml::aggregators.clam_mb que no son hiperparámetros del modelo.
_NON_MODEL_KEYS: frozenset[str] = frozenset({"loss"})


class DeviceAwareSmoothTop1SVM(SmoothTop1SVM):
    """``SmoothTop1SVM`` compatible con ``model.to(device)``.

    En ``smooth-topk``, ``F_s``/``F_h`` capturan el tensor ``labels`` en su construcción y solo
    ``.cuda()`` los regenera; ``.to(device)`` deja ``labels`` en el dispositivo nuevo pero las
    funciones apuntan al viejo. Aquí se regeneran las pérdidas en cada movimiento.
    """

    def __init__(self, n_classes: int = 2) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # silencia "Setting tau to 1.0"
            super().__init__(n_classes=n_classes)

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> "DeviceAwareSmoothTop1SVM":
        out = super()._apply(fn, *args, **kwargs)
        self.get_losses()
        return out


class _ClassAttention(nn.Module):
    """Red de atención con un tronco común y una puntuación por clase.

    Args:
        embed_dim: Dimensión de los *embeddings* de parche.
        attention_dim: Dimensión oculta del tronco de atención.
        num_classes: Número de puntuaciones (una por clase).
        dropout: *Dropout* aplicado a cada rama del tronco.
        gate: Si es ``True`` multiplica la rama ``tanh`` por una puerta sigmoide.
    """

    def __init__(self, embed_dim: int, attention_dim: int, num_classes: int, dropout: float, gate: bool) -> None:
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(embed_dim, attention_dim), nn.Tanh(), nn.Dropout(dropout))
        self.attention_b = (
            nn.Sequential(nn.Linear(embed_dim, attention_dim), nn.Sigmoid(), nn.Dropout(dropout)) if gate else None
        )
        self.attention_c = nn.Linear(attention_dim, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Puntuaciones sin normalizar ``[K, M]`` a partir de *embeddings* de parche ``[M, E]``."""
        hidden = self.attention_a(h)
        if self.attention_b is not None:
            hidden = hidden * self.attention_b(h)
        return self.attention_c(hidden).transpose(0, 1)


class CLAMMB(nn.Module):
    """CLAM multi-rama: atención, clasificador y agrupamiento de instancias propios por clase.

    Args:
        in_dim: Dimensión de los embeddings de parche (1536 para H-optimus-0).
        embed_dim: Dimensión tras la capa de embedding.
        n_fc_layers: Capas densas del embedding (con *dropout* entre capas si hay más de una).
        dropout: *Dropout* de la atención.
        gate: Atención con puerta (``tanh`` por ``sigmoid``).
        attention_dim: Dimensión oculta de la atención.
        num_classes: Número de clases (igual al número de ramas).
        k_sample: Parches de mayor y menor atención muestreados en cada rama (``B``).
        subtyping: Supervisa también las ramas de las clases ausentes (clases excluyentes).
        instance_loss_fn: ``'svm'`` (smooth top-1 SVM) o ``'ce'``.
        bag_weight: Peso ``c`` de la pérdida de lámina.
        n_branches: Opcional; si se indica debe ser igual a ``num_classes``.

    Raises:
        ValueError: Si ``n_branches`` o ``instance_loss_fn`` no son válidos.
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
        if instance_loss_fn not in ("svm", "ce"):
            raise ValueError(f"instance_loss_fn debe ser 'svm' o 'ce', recibido: {instance_loss_fn!r}")
        super().__init__()
        self.in_dim, self.embed_dim, self.num_classes = in_dim, embed_dim, num_classes
        self.k_sample, self.subtyping, self.bag_weight = k_sample, subtyping, bag_weight

        layers: list[nn.Module] = []
        width = in_dim
        for depth in range(n_fc_layers):
            layers += [nn.Linear(width, embed_dim), nn.ReLU()]
            if depth < n_fc_layers - 1:
                layers.append(nn.Dropout(dropout))
            width = embed_dim
        self.patch_embed = nn.Sequential(*layers)
        self.global_attn = _ClassAttention(embed_dim, attention_dim, num_classes, dropout, gate)
        self.classifiers = nn.ModuleList(nn.Linear(embed_dim, 1) for _ in range(num_classes))
        self.instance_classifiers = nn.ModuleList(nn.Linear(embed_dim, 2) for _ in range(num_classes))
        self.instance_loss_fn = DeviceAwareSmoothTop1SVM(n_classes=2) if instance_loss_fn == "svm" else nn.CrossEntropyLoss()
        self._reset_linear_layers()

    def _reset_linear_layers(self) -> None:
        """He uniforme en los pesos de todas las capas densas y sesgos a cero."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    @classmethod
    def from_config(cls, cfg: dict[str, Any], num_classes: int) -> "CLAMMB":
        """Instancia desde ``config_wsi.yaml::aggregators.clam_mb`` (ignora claves no-modelo)."""
        kwargs = {key: value for key, value in cfg.items() if key not in _NON_MODEL_KEYS}
        return cls(num_classes=num_classes, **kwargs)

    def _clustering_loss(self, h: torch.Tensor, attention: torch.Tensor, target: int) -> torch.Tensor:
        """Pérdida de agrupamiento de instancias (``L_patch``).

        Args:
            h: *Embeddings* de parche ``[M, E]``.
            attention: Atención normalizada ``[K, M]``.
            target: Índice de la clase verdadera de la lámina.

        Returns:
            Escalar; con ``subtyping`` es la media entre las ``K`` ramas.
        """
        branch_losses = []
        for m, classifier in enumerate(self.instance_classifiers):
            is_target = m == target
            if not (is_target or self.subtyping):
                continue
            patches = h[torch.topk(attention[m], self.k_sample).indices]
            pseudo = h.new_full((self.k_sample,), int(is_target), dtype=torch.long)
            if is_target:  # evidencia negativa: los parches de menor atención
                lowest = torch.topk(attention[m], self.k_sample, largest=False).indices
                patches = torch.cat([patches, h[lowest]])
                pseudo = torch.cat([pseudo, torch.zeros_like(pseudo)])
            branch_losses.append(self.instance_loss_fn(classifier(patches), pseudo))
        total = sum(branch_losses)
        return total / self.num_classes if self.subtyping else total

    def forward(
        self,
        h: torch.Tensor,
        label: Optional[torch.Tensor] = None,
        loss_fn: Optional[nn.Module] = None,
        return_attention: bool = True,
        return_slide_feats: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Paso de una lámina.

        Args:
            h: Embeddings de parche ``[1, M, D]`` o ``[M, D]``.
            label: Clase de la lámina ``[1]``.
            loss_fn: Pérdida de lámina (``L_slide``), p. ej. entropía cruzada.
            return_attention: Añade a ``log`` las puntuaciones sin normalizar ``[K, M]``.
            return_slide_feats: Añade a ``log`` los vectores de lámina ``[K, E]``.

        Returns:
            ``({"logits": [1, K], "loss": escalar}, log)``.

        Raises:
            ValueError: Si faltan ``label`` o ``loss_fn``, o el lote tiene más de una lámina.
        """
        if label is None or loss_fn is None:
            raise ValueError("CLAM-MB requiere label y loss_fn")
        if h.dim() == 3:
            if h.shape[0] != 1:
                raise ValueError(f"CLAM-MB procesa una lámina por paso, recibidas {h.shape[0]}")
            h = h[0]

        embedded = self.patch_embed(h)
        scores = self.global_attn(embedded)
        attention = torch.softmax(scores, dim=1)
        slide_feats = attention @ embedded
        logits = torch.cat([clf(slide_feats[m]) for m, clf in enumerate(self.classifiers)]).unsqueeze(0)

        slide_loss = loss_fn(logits, label)
        patch_loss = self._clustering_loss(embedded, attention, int(label.item()))
        loss = self.bag_weight * slide_loss + (1.0 - self.bag_weight) * patch_loss

        log: dict[str, Any] = {"instance_loss": patch_loss.item(), "cls_loss": slide_loss.item(), "loss": loss.item()}
        if return_attention:
            log["attention"] = scores
        if return_slide_feats:
            log["slide_feats"] = slide_feats
        return {"logits": logits, "loss": loss}, log

    @staticmethod
    def pool_branch_features(slide_feats: torch.Tensor) -> torch.Tensor:
        """Media de los vectores de lámina ``[K, E]`` como embedding único ``[1, E]``."""
        return slide_feats.mean(dim=0, keepdim=True)
