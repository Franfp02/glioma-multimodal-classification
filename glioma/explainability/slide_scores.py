"""Probabilidades ABMIL POR LÁMINA del conjunto de prueba independiente (solo informativas, para elegir qué lámina de cada paciente explicar).

Reproduce EXACTAMENTE la ruta de inferencia de ``scripts/07_evaluate_final_models_test.py`` (:func:`glioma.models.final_test_inference.predict_wsi`):
mismo checkpoint verificado por SHA-256, ``SlideBagDataset`` sobre los ``.npy`` de referencia (``overlap = 0``) validados contra ``wsi_patch_counts.csv``,
``make_loader`` con la sección ``dataloader`` y la misma semilla, y :func:`glioma.models.mil_training.evaluate` (``eval()``, un ``softmax`` por lámina con
semilla ``slide_seed``), ahora bajo ``torch.inference_mode()``. Solo cambia el último paso: NO se promedia por paciente. Como control de integridad, el promedio
por paciente de estas probabilidades debe reproducir ``prob_wsi_*`` de ``final_test_patient_predictions.csv``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from glioma.data.final_test_cohort import blind_test_patients, load_test_slides, verify_sha256
from glioma.data.wsi_bags import SlideBagDataset, make_loader
from glioma.models.mil_training import aggregate_patients, evaluate

logger = logging.getLogger(__name__)
SLIDE_RE = re.compile(r"-(?P<kind>[A-Z]{2})(?P<number>\d*)\.")
CHECK_ATOL: float = 1e-3


def slide_kind(slide_id: str) -> tuple[str, int]:
    """``(tipo, número)`` del código de corte del barcode (``-DX1.`` -> ``('DX', 1)``; ``-TS2.`` -> ``('TS', 2)``; sin código -> ``('??', 0)``)."""
    match = SLIDE_RE.search(slide_id)
    return (match["kind"], int(match["number"] or 0)) if match else ("??", 0)


def slide_probabilities(paths: Mapping[str, Path], cfg_g: dict[str, Any], cfg_w: dict[str, Any], model: nn.Module, classes: Sequence[str],
                        patients: Sequence[str], device: torch.device, seed: int, predictions: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Probabilidades por lámina de todas las láminas válidas de ``patients`` (conjunto de prueba independiente).

    ``predictions`` (``final_test_patient_predictions.csv``) solo se usa para el control de integridad del promedio por paciente.

    Returns:
        ``(tabla, diferencia máxima del control)``; la tabla tiene ``patient_id, slide_id, n_patches, slide_type, slide_number,
        slide_prob_<clase>…, slide_pred_class`` (orden de ``load_test_slides``).

    Raises:
        ValueError: Si la partición cambió (SHA-256), el orden de clases no coincide, algún paciente no es de test o falta alguna lámina válida.
    """
    verify_sha256(paths["processed_splits"], cfg_g["statistical_testing"]["external_test"]["patient_splits_sha256"])
    target = cfg_g["project"]["target_variable"]
    if list(classes) != list(cfg_g["project"]["classes"]):
        raise ValueError(f"Orden de clases del checkpoint {list(classes)} distinto de config_global {cfg_g['project']['classes']}")
    test = blind_test_patients(paths, target)
    unknown = sorted(set(patients) - set(test["patient_id"]))
    if unknown:
        raise ValueError(f"{len(unknown)} pacientes no pertenecen al conjunto de prueba independiente, p. ej. {unknown[:3]}")
    index = {c: i for i, c in enumerate(classes)}
    labels = test.set_index("patient_id")[target].map(index)
    slides = load_test_slides(paths, labels, sorted(patients), int(cfg_w["feature_extraction"]["embedding_dim"]))
    loader = make_loader(SlideBagDataset(slides), cfg_w["dataloader"], seed=seed, persistent=False)
    with torch.inference_mode():
        proba, _ = evaluate(model.eval(), loader, slides, device, nn.CrossEntropyLoss(), seed)
    out = slides[["patient_id", "slide_id", "n_patches"]].copy()
    kinds = [slide_kind(s) for s in out["slide_id"]]
    out["slide_type"], out["slide_number"] = [k for k, _ in kinds], [n for _, n in kinds]
    for i, name in enumerate(classes):
        out[f"slide_prob_{name}"] = proba[:, i]
    out["slide_pred_class"] = [classes[i] for i in proba.argmax(axis=1)]
    ids, _, mean = aggregate_patients(slides, proba)
    diff = check_against_patient_predictions(dict(zip(ids, mean)), classes, predictions)
    logger.info("Inferencia por lámina: %d láminas de %d pacientes (dispositivo %s) | control vs prob_wsi_* del CSV: diferencia máx. %.2e", len(out), len(ids), device, diff)
    return out, diff


def check_against_patient_predictions(aggregated: Mapping[str, np.ndarray], classes: Sequence[str], predictions: pd.DataFrame) -> float:
    """Máxima diferencia absoluta entre el promedio por paciente de las láminas y ``prob_wsi_*`` del CSV.

    Raises:
        ValueError: Si la diferencia supera :data:`CHECK_ATOL` (otro modelo, otros embeddings o una partición distinta).
    """
    table = predictions.set_index("patient_id")
    ids = [p for p in aggregated if p in table.index]
    expected = table.loc[ids, [f"prob_wsi_{c}" for c in classes]].to_numpy(dtype=float)
    diff = float(np.abs(np.stack([aggregated[p] for p in ids]) - expected).max()) if ids else float("nan")
    if not diff <= CHECK_ATOL:
        raise ValueError(f"El promedio por paciente de las probabilidades por lámina difiere de prob_wsi_* del CSV en {diff:.2e} (> {CHECK_ATOL}): "
                         "el modelo o los embeddings no coinciden con los de la evaluación final")
    return diff
