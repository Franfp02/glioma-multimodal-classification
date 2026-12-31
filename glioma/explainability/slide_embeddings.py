"""Embeddings de lámina (512-D) del test independiente: selección estricta de láminas, extracción con el ABMIL congelado y grupos de TSS.

* **Selección** (:func:`select_test_slides`): láminas del registro de explicabilidad con ``split == 'test'``, contrastadas con la fuente oficial de particiones
  (``patient_splits.csv`` verificado por SHA-256 y :func:`glioma.data.final_test_cohort.blind_test_patients`): ningún paciente de ``train`` (ni de ningún otro split distinto
  de ``test``) puede entrar y no puede faltar ninguna lámina válida de un paciente de test.
* **Extracción** (:func:`embed_slides`): bolsa de referencia (``overlap = 0``, ``.npy`` validados contra ``wsi_patch_counts.csv``) -> ``z = sum_k a_k h_k``
  (:func:`glioma.explainability.abmil_scoring.slide_embedding`), justo antes del clasificador final; ``eval()`` + ``torch.no_grad()``.
* **TSS** (:func:`tss_code`, :func:`group_tss`): código del barcode ``TCGA-<TSS>-...``; los ``top`` más frecuentes y el resto agrupado como ``Otros``.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from glioma.data.development import read_patient_splits
from glioma.data.final_test_cohort import blind_test_patients, verify_sha256
from glioma.explainability.abmil_scoring import slide_embedding
from glioma.explainability.heatmap_pipeline import load_reference
from glioma.explainability.slide_registry import TEST_SPLIT, SlideRecord

logger = logging.getLogger(__name__)
OTHERS: str = "Otros"


def select_test_slides(records: Sequence[SlideRecord], paths: Mapping[str, Path], cfg_global: dict[str, Any]) -> list[SlideRecord]:
    """Láminas válidas del test independiente (ordenadas por ``slide_id``), con verificación explícita de que no hay ninguna de ``train``.

    Raises:
        ValueError: Si la partición cambió (SHA-256), alguna lámina no es de ``split == 'test'``, algún paciente seleccionado no es del test oficial o pertenece a otro split, o falta
            alguna lámina válida de un paciente de test.
    """
    verify_sha256(paths["processed_splits"], cfg_global["statistical_testing"]["external_test"]["patient_splits_sha256"])
    splits = read_patient_splits(paths)
    official = set(blind_test_patients(paths, cfg_global["project"]["target_variable"])["patient_id"])
    others = set(splits.loc[splits["split"] != TEST_SPLIT, "patient_id"])
    selected = sorted((r for r in records if r.split == TEST_SPLIT), key=lambda r: r.slide_id)
    patients = {r.patient_id for r in selected}
    leaked = sorted(patients & others)
    if leaked or any(r.split != TEST_SPLIT for r in selected) or not patients <= official:
        raise ValueError(f"Selección contaminada: pacientes de otro split {leaked[:3]} o ajenos al test oficial {sorted(patients - official)[:3]}")
    expected = {r.slide_id for r in records if r.patient_id in official}
    if expected != {r.slide_id for r in selected}:
        raise ValueError(f"Faltan o sobran láminas del test: {sorted(expected ^ {r.slide_id for r in selected})[:3]}")
    logger.info("Test independiente: %d láminas de %d pacientes | splits en patient_splits.csv: %s | pacientes de otros splits en la selección: 0",
                len(selected), len(patients), dict(Counter(splits["split"])))
    return selected


def embed_slides(records: Sequence[SlideRecord], model: nn.Module, embedding_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """``(Z [N, D'], probs [N, C])`` de las láminas, en el orden de ``records``, con ``model.eval()`` y ``torch.no_grad()``.

    Raises:
        ValueError: Si algún embedding no es finito.
    """
    model.eval()
    embeddings, probs = [], []
    for i, record in enumerate(records, start=1):
        z, p = slide_embedding(model, load_reference(record, embedding_dim))
        embeddings.append(z)
        probs.append(p)
        if i % 25 == 0 or i == len(records):
            logger.info("Embeddings de lámina: %d/%d (última %s, K=%d parches)", i, len(records), record.short_id, record.n_patches)
    z_all, p_all = np.stack(embeddings), np.stack(probs)
    if not np.isfinite(z_all).all():
        raise ValueError("Hay embeddings de lámina no finitos")
    return z_all, p_all


def tss_code(patient_id: str) -> str:
    """Código TSS de ``TCGA-<TSS>-<participante>``.

    Raises:
        ValueError: Si el identificador no tiene el formato TCGA.
    """
    parts = patient_id.split("-")
    if len(parts) < 3 or parts[0] != "TCGA" or not parts[1]:
        raise ValueError(f"'{patient_id}' no tiene el formato TCGA-<TSS>-<participante>")
    return parts[1]


def group_tss(codes: Sequence[str], top: int) -> tuple[list[str], list[tuple[str, int]]]:
    """Etiqueta de grupo por lámina (``top`` TSS más frecuentes y ``Otros``) y la leyenda ``[(grupo, n)]`` (por frecuencia; ``Otros`` al final).

    Los empates de frecuencia se resuelven por orden alfabético del código (determinista).
    """
    counts = Counter(codes)
    ranked = sorted(counts, key=lambda c: (-counts[c], c))[:top]
    groups = [c if c in ranked else OTHERS for c in codes]
    legend = [(c, counts[c]) for c in ranked] + ([(OTHERS, sum(1 for g in groups if g == OTHERS))] if OTHERS in groups else [])
    return groups, legend
