"""Evaluación única de los 5 modelos definitivos sobre el conjunto de prueba independiente (20 %): verificación, inferencia y estadística.

Orden de las operaciones (cualquier fallo de integridad detiene la ejecución con ``ValueError`` antes de calcular ninguna predicción):

1. :func:`verify_frozen_inputs`: SHA-256 de la partición, manifiestos de los artefactos de 06a/06b, ``patient_id`` idénticos en la
   partición y en las fuentes transcriptómica y morfológica, e intersección vacía entre el test y TODOS los pacientes usados para
   ajustar algún modelo (desarrollo, entrenamiento de 06a y entrenamiento y validación de 06b).
2. :func:`predict_all`: proyección con el preprocesador congelado, clasificadores de 06a, ABMIL de 06b (probabilidades promediadas por
   paciente) y fusión calibrada de 06c con parámetros congelados. No se reajusta nada con el test.
3. :func:`compute_statistics`: *bootstrap* estratificado (mismos remuestreos para todos los modelos), IC 95 % percentil y contrastes
   pareados del AUROC con Benjamini-Hochberg por bloque de comparaciones.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import torch

from glioma.data.final_test_cohort import (assert_no_leakage, assert_patient_alignment, blind_test_patients, development_ids,
                                           load_test_counts, load_test_slides, rna_sample_patients, verify_sha256)
from glioma.data.rna_preprocessor import RnaPreprocessor
from glioma.evaluation.bootstrap_inference import (BootstrapResult, benjamini_hochberg, bootstrap_models, paired_difference_test,
                                                   percentile_interval, point_estimates, stratified_bootstrap_indices)
from glioma.evaluation.classification_metrics import METRIC_NAMES
from glioma.models.final_test_inference import (RnaModel, evidence_vectors, load_rna_models, predict_rna, predict_wsi,
                                                  read_wsi_metadata)
from glioma.models.multimodal_fusion import CalibratedLogOpinionPool
from glioma.utils.integrity import file_sha256
from glioma.utils.model_io import verify_manifest

logger = logging.getLogger(__name__)
KEYS: tuple[str, ...] = ("rna", "panel1", "panel2", "wsi", "mm")
TABLE_LABELS: dict[str, str] = {"rna": "RNA Stabl", "panel1": "Sub-panel 1", "panel2": "Sub-panel 2", "wsi": "WSI ABMIL", "mm": "Multimodal"}
BLOCKS: dict[str, tuple[tuple[str, str], ...]] = {
    "rnaseq_baselines": (("rna", "panel1"), ("rna", "panel2")),
    "final_models": (("rna", "wsi"), ("mm", "rna"), ("mm", "wsi"))}


@dataclass
class FrozenContext:
    """Entradas verificadas del conjunto de prueba independiente y los artefactos congelados de 06a, 06b y 06c."""

    patients: list[str]
    y: np.ndarray
    classes: list[str]
    slides: pd.DataFrame
    pre: RnaPreprocessor
    rna_models: dict[str, RnaModel]
    rna_meta: dict[str, Any]
    wsi_meta: dict[str, Any]
    pool: CalibratedLogOpinionPool
    input_sha256: dict[str, str]


@dataclass
class TestStatistics:
    """Resultado estadístico: estimaciones puntuales, IC 95 %, muestras *bootstrap* y contrastes por bloque."""

    __test__ = False                      # no es una clase de pruebas para pytest
    point: dict[str, dict[str, float]]
    interval: dict[str, dict[str, tuple[float, float]]]
    boot: dict[str, BootstrapResult]
    blocks: dict[str, list[dict[str, Any]]]
    fpr_grid: np.ndarray
    recall_grid: np.ndarray
    n_boot: int


def verify_frozen_inputs(paths: Mapping[str, Path], cfg_g: dict[str, Any], cfg_w: dict[str, Any], wsi_checkpoint: Path,
                         pool_path: Path) -> FrozenContext:
    """Verifica la integridad de todas las entradas y devuelve el contexto; no calcula predicciones ni abre los conteos del test.

    Raises:
        ValueError: Si cambia la partición (SHA-256), fallan las alineaciones de pacientes o de clases, hay fuga, o un artefacto no
            coincide con su manifiesto.
    """
    classes, target = list(cfg_g["project"]["classes"]), cfg_g["project"]["target_variable"]
    splits_sha = verify_sha256(paths["processed_splits"], cfg_g["statistical_testing"]["external_test"]["patient_splits_sha256"])
    test = blind_test_patients(paths, target)
    patients = test["patient_id"].tolist()
    y = test[target].map({c: i for i, c in enumerate(classes)}).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError("Hay pacientes de test sin Clase_Molecular válida")
    y = y.astype(int)
    pre, rna_models, rna_meta = load_rna_models(paths["final_models_dir"] / "rnaseq")
    verify_manifest(Path(pool_path).parent, f"manifest_{Path(pool_path).stem}.json")
    wsi_meta, pool = read_wsi_metadata(wsi_checkpoint), CalibratedLogOpinionPool.load(pool_path)
    for name, found in (("06a", rna_meta["classes"]), ("06b", wsi_meta["classes"]), ("06c", list(pool.classes))):
        if list(found) != classes:
            raise ValueError(f"El orden de clases de {name} {found} no coincide con config_global {classes}")
    assert_no_leakage(patients, {"desarrollo (split train)": development_ids(paths), "06a entrenamiento": rna_meta["patients"],
                                 "06b entrenamiento": wsi_meta["fit_patients"], "06b validación": wsi_meta["val_patients"]})
    slides = load_test_slides(paths, pd.Series(dict(zip(patients, y))), patients, cfg_w["feature_extraction"]["embedding_dim"])
    assert_patient_alignment(patients, rna_sample_patients(paths).tolist(), slides["patient_id"].unique().tolist())
    hashes = {"patient_splits.csv": splits_sha, "counts_test_raw.parquet": file_sha256(paths["counts_test_raw"]),
              "wsi_patch_counts.csv": file_sha256(paths["wsi_patch_counts"]), "abmil_final_model.pt": file_sha256(wsi_checkpoint),
              "multimodal_final_model.json": file_sha256(pool_path), "rna_preprocessor.npz": file_sha256(paths["final_models_dir"] / "rnaseq" / "rna_preprocessor.npz"),
              **{m["file"]: file_sha256(paths["final_models_dir"] / "rnaseq" / m["file"]) for m in rna_meta["models"]}}
    logger.info("Integridad verificada: %d pacientes de test (%s), partición SHA-256 %s", len(patients),
                {c: int((y == i).sum()) for i, c in enumerate(classes)}, splits_sha[:12])
    return FrozenContext(patients, y, classes, slides, pre, rna_models, rna_meta, wsi_meta, pool, hashes)


def predict_all(ctx: FrozenContext, paths: Mapping[str, Path], cfg_w: dict[str, Any], wsi_checkpoint: Path, device: torch.device,
                seed: int) -> dict[str, np.ndarray]:
    """Probabilidades ``[pacientes, K]`` de los cinco modelos (claves de :data:`KEYS`), alineadas con ``ctx.patients``."""
    counts = load_test_counts(paths, ctx.patients, pd.Index(ctx.pre.tmm_state.gene_ids))
    probas = predict_rna(ctx.pre, ctx.rna_models, counts)
    ids, labels, probas["wsi"] = predict_wsi(wsi_checkpoint, ctx.slides, cfg_w, device, seed)
    if ids != ctx.patients or not np.array_equal(labels, ctx.y):
        raise ValueError("Las probabilidades del ABMIL no están alineadas con los pacientes de test")
    probas["mm"] = ctx.pool.predict_proba(probas["rna"], probas["wsi"])
    return {k: probas[k] for k in KEYS}


def compute_statistics(y: np.ndarray, probas: Mapping[str, np.ndarray], ext_cfg: Mapping[str, Any], seed: int) -> TestStatistics:
    """Estimaciones puntuales, IC 95 % por percentiles y contrastes pareados del AUROC (BH por bloque).

    Args:
        y: Etiquetas enteras del test.
        probas: ``{modelo: probabilidades}`` con las claves de :data:`KEYS`.
        ext_cfg: ``statistical_testing.external_test`` de ``config_global.yaml``.
        seed: Semilla del remuestreo (42).
    """
    n_boot, level = int(ext_cfg["n_bootstraps"]), float(ext_cfg["ci_level"])
    fpr_grid = recall_grid = np.linspace(0.0, 1.0, int(ext_cfg["curve_grid_points"]))
    indices = stratified_bootstrap_indices(y, n_boot, seed)
    boot = bootstrap_models(y, probas, indices, fpr_grid, recall_grid, int(ext_cfg["bootstrap_n_jobs"]))
    point = {k: point_estimates(y, probas[k]) for k in probas}
    interval = {k: {m: tuple(float(v) for v in percentile_interval(boot[k].metrics[:, i], level)) for i, m in enumerate(METRIC_NAMES)}
                for k in probas}
    auroc = METRIC_NAMES.index("auroc")
    blocks: dict[str, list[dict[str, Any]]] = {}
    for name, pairs in BLOCKS.items():
        rows = [{"label": f"{TABLE_LABELS[a]} vs {TABLE_LABELS[b]}", "a": a, "b": b,
                 **paired_difference_test(boot[a].metrics[:, auroc], boot[b].metrics[:, auroc], point[a]["auroc"], point[b]["auroc"], level)}
                for a, b in pairs]
        for row, adjusted in zip(rows, benjamini_hochberg([r["p_value"] for r in rows])):
            row["p_adjusted"] = float(adjusted)
        blocks[name] = rows
    return TestStatistics(point, interval, boot, blocks, fpr_grid, recall_grid, n_boot)


def prediction_table(ctx: FrozenContext, probas: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Predicciones paciente a paciente con probabilidades, clases predichas, vectores de evidencia y marcas de acuerdo/corrección.

    ``evidence_vector_*`` es ``z_m / T_m`` (CLR calibrado por temperatura, valores separados por ``;``); ``is_consensus`` indica que RNA y WSI
    predicen la misma clase; ``is_error_corrected_by_multimodal`` que el multimodal acierta cuando al menos un modelo unimodal falla.
    """
    classes = ctx.classes
    names = np.asarray(classes)
    frame = pd.DataFrame({"patient_id": ctx.patients, "true_class": names[ctx.y]})
    for key, tag in (("rna", "rna"), ("wsi", "wsi"), ("mm", "mm"), ("panel1", "panel1"), ("panel2", "panel2")):
        for i, cls in enumerate(classes):
            frame[f"prob_{tag}_{cls}"] = probas[key][:, i]
        frame[f"pred_{tag}"] = names[probas[key].argmax(axis=1)]
        if key == "wsi":
            for modality in ("rna", "wsi"):
                frame[f"evidence_vector_{modality}"] = [";".join(f"{v:.6f}" for v in row)
                                                        for row in evidence_vectors(ctx.pool, probas[modality], modality)]
    unimodal_wrong = (frame["pred_rna"] != frame["true_class"]) | (frame["pred_wsi"] != frame["true_class"])
    frame["is_consensus"] = frame["pred_rna"] == frame["pred_wsi"]
    frame["is_error_corrected_by_multimodal"] = unimodal_wrong & (frame["pred_mm"] == frame["true_class"])
    order = ["patient_id", "true_class", *[c for c in frame.columns if c.startswith("prob_rna_")], "pred_rna",
             *[c for c in frame.columns if c.startswith("prob_wsi_")], "pred_wsi",
             *[c for c in frame.columns if c.startswith("prob_mm_")], "pred_mm", "evidence_vector_rna", "evidence_vector_wsi",
             "is_consensus", "is_error_corrected_by_multimodal"]
    return frame[order + [c for c in frame.columns if c not in order]]
