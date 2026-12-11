"""Inferencia de los modelos definitivos (06a, 06b y 06c) sobre pacientes nuevos, sin ningún reajuste.

* **Transcriptómica (06a):** el preprocesador congelado (:class:`glioma.data.rna_preprocessor.RnaPreprocessor`) proyecta los conteos con
  los factores TMM, la media y la desviación por gen aprendidos solo en desarrollo (``project_log2_cpm`` + ``apply_zscore``), y cada
  clasificador (firma de Stabl y sub-paneles de la literatura) usa las columnas de sus genes.
* **Histopatología (06b):** ABMIL por lámina (``softmax`` de los logits), con las probabilidades promediadas por paciente
  :math:`\\bar p^{(i)} = \\frac{1}{M_i}\\sum_j \\mathrm{Softmax}(s^{(i,j)})` (:func:`glioma.models.mil_training.aggregate_patients`).
* **Multimodal (06c):** :class:`glioma.models.multimodal_fusion.CalibratedLogOpinionPool` con sus tres parámetros congelados.

Antes de cargar cada artefacto se verifica su SHA-256 contra el manifiesto escrito al entrenarlo. Las etiquetas del test solo se
pasan a ``evaluate`` porque la interfaz de MIL-Lab calcula la pérdida en el mismo paso; ABMIL no las usa para predecir.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from glioma.data.rna_preprocessor import RnaPreprocessor
from glioma.data.wsi_bags import SlideBagDataset, make_loader
from glioma.models.final_wsi import load_final_model
from glioma.models.mil_training import aggregate_patients, evaluate
from glioma.models.multimodal_fusion import CalibratedLogOpinionPool, clr_logits
from glioma.models.rna_classifiers import selected_columns
from glioma.utils.model_io import load_classifier, verify_manifest

logger = logging.getLogger(__name__)
GROUP_KEYS: dict[str, str] = {"stabl_signature": "rna", "panel_1_minimal": "panel1", "panel_2_extended": "panel2"}


@dataclass
class RnaModel:
    """Clasificador transcriptómico definitivo y las columnas (sobre la matriz Z-score) de sus genes."""

    key: str
    group: str
    classifier: str
    estimator: Any
    columns: np.ndarray
    symbols: list[str]


def load_rna_models(model_dir: Path) -> tuple[RnaPreprocessor, dict[str, RnaModel], dict[str, Any]]:
    """Carga el preprocesador y los tres clasificadores de 06a tras verificar el manifiesto.

    Returns:
        ``(preprocesador, {clave: RnaModel}, metadatos)``; las claves son ``rna``, ``panel1`` y ``panel2``.

    Raises:
        ValueError: Si un artefacto no coincide con su SHA-256, falta un grupo o un gen no está en el preprocesador.
    """
    model_dir = Path(model_dir)
    verify_manifest(model_dir)
    meta = json.loads((model_dir / "final_rnaseq_metadata.json").read_text(encoding="utf-8"))
    pre = RnaPreprocessor.load(model_dir)
    by_group = {m["group"]: m for m in meta["models"]}
    if set(by_group) != set(GROUP_KEYS):
        raise ValueError(f"Los modelos de 06a deben ser {sorted(GROUP_KEYS)}, no {sorted(by_group)}")
    models: dict[str, RnaModel] = {}
    for group, key in GROUP_KEYS.items():
        spec = by_group[group]
        columns = pd.Index(pre.gene_ids).get_indexer(spec["gene_ids"])
        if (columns < 0).any():
            raise ValueError(f"{group}: genes ausentes en el preprocesador congelado")
        estimator = load_classifier(model_dir / spec["file"])
        if list(estimator.classes_) != list(range(len(meta["classes"]))):
            raise ValueError(f"{group}: el orden de clases del clasificador no es 0..K-1")
        models[key] = RnaModel(key, group, spec["classifier"], estimator, columns, spec["symbols"])
    return pre, models, meta


def predict_rna(pre: RnaPreprocessor, models: dict[str, RnaModel], counts: pd.DataFrame) -> dict[str, np.ndarray]:
    """Probabilidades ``[pacientes, K]`` de cada modelo transcriptómico sobre ``counts`` (genes x pacientes) proyectados con 06a."""
    x = pre.transform(counts)
    return {key: model.estimator.predict_proba(selected_columns(x, model.columns)) for key, model in models.items()}


def read_wsi_metadata(checkpoint: Path) -> dict[str, Any]:
    """Metadatos de 06b (``abmil_final_model_metadata.json``), tras verificar el manifiesto del ABMIL definitivo."""
    checkpoint = Path(checkpoint)
    verify_manifest(checkpoint.parent, f"manifest_{checkpoint.stem}.json")
    return json.loads((checkpoint.parent / f"{checkpoint.stem}_metadata.json").read_text(encoding="utf-8"))


def predict_wsi(checkpoint: Path, slides: pd.DataFrame, wsi_cfg: dict[str, Any], device: torch.device, seed: int
                ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Probabilidades por paciente del ABMIL definitivo (media de los ``softmax`` de sus láminas).

    Args:
        checkpoint: ``abmil_final_model.pt``.
        slides: Tabla de láminas del test (``patient_id``, ``slide_id``, ``path``, ``label``, ``n_patches``).
        wsi_cfg: ``config_wsi.yaml`` (sección ``dataloader``).
        device: Dispositivo de inferencia.
        seed: Semilla del ``DataLoader``.

    Returns:
        ``(patient_ids ordenados, etiquetas enteras, probabilidades [pacientes, K])``.
    """
    model = load_final_model(checkpoint, device)
    loader = make_loader(SlideBagDataset(slides), wsi_cfg["dataloader"], seed=seed, persistent=False)
    slide_proba, _ = evaluate(model, loader, slides, device, nn.CrossEntropyLoss(), seed)
    return aggregate_patients(slides, slide_proba)


def evidence_vectors(pool: CalibratedLogOpinionPool, proba: np.ndarray, modality: str) -> np.ndarray:
    """Evidencia calibrada de una modalidad, ``z_m / T_m`` (CLR dividido por la temperatura), que entra en la combinación log-lineal."""
    temperature = {"rna": pool.t_rna, "wsi": pool.t_wsi}[modality]
    return clr_logits(proba, pool.epsilon) / temperature
