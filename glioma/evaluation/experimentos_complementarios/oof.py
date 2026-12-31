"""Predicciones *out-of-fold* guardadas de los ganadores de los torneos y de la fusión tardía (20 particiones) y predicciones del conjunto de prueba independiente.

Reutiliza :mod:`glioma.data.tournament_predictions` (con sus verificaciones de alineación y de no solapamiento con el test) y
:class:`glioma.models.multimodal_fusion.CalibratedLogOpinionPool`. Las probabilidades de la fusión en cada partición se obtienen como en
``glioma/models/final_multimodal_run.py::evaluate_folds``: parámetros ajustados con las 4 particiones restantes de la misma repetición.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from glioma.data.development import read_patient_splits
from glioma.data.tournament_predictions import align_predictions, development_and_test_patients, read_winner_predictions
from glioma.evaluation.experimentos_complementarios.common import ExperimentContext
from glioma.models.final_multimodal_run import modality_probabilities
from glioma.models.multimodal_fusion import CalibratedLogOpinionPool

logger = logging.getLogger(__name__)
TEST_PREDICTIONS = "results/metrics/final_test_patient_predictions.csv"


def load_oof_table(ctx: ExperimentContext) -> pd.DataFrame:
    """Tabla alineada (``partition_id, repeat, fold, patient_id, y_true, rna_k, wsi_k``) de los ganadores de ambos torneos; se cachea en ``ctx.cache``."""
    if "oof" in ctx.cache:
        return ctx.cache["oof"]
    fusion, classes = ctx.cfg_m["fusion"], ctx.classes
    inputs = fusion["inputs"]
    ids = [int(p["partition_id"]) for p in ctx.partitions]
    rna_name, wsi_name = f"{inputs['rna']['group']}__{inputs['rna']['classifier']}", inputs["wsi"]["aggregator"]
    rna, _ = read_winner_predictions(ctx.root / inputs["rna"]["checkpoint_dir"], rna_name, ids, classes, "rna")
    wsi, _ = read_winner_predictions(ctx.root / inputs["wsi"]["checkpoint_dir"], wsi_name, ids, classes, "wsi")
    development, test = development_and_test_patients(read_patient_splits(ctx.paths))
    table = align_predictions(rna, wsi, ctx.partitions, development, test, len(classes), inputs["n_repeats"])
    ctx.cache["oof"] = table
    return table


def add_nested_fusion(ctx: ExperimentContext, table: pd.DataFrame) -> pd.DataFrame:
    """Añade ``mm_k``: probabilidades de la fusión ajustada con las otras 4 particiones de la misma repetición (``evaluate_folds``)."""
    out = table.copy()
    k = len(ctx.classes)
    for c in range(k):
        out[f"mm_{c}"] = np.nan
    for _, block in table.groupby("repeat", sort=True):
        for fold, test in block.groupby("fold", sort=True):
            fit = block[block["fold"] != fold]
            pool = CalibratedLogOpinionPool.from_config(ctx.cfg_m["fusion"], ctx.classes).fit(*modality_probabilities(fit, k))
            p_rna, p_wsi, _ = modality_probabilities(test, k)
            out.loc[test.index, [f"mm_{c}" for c in range(k)]] = pool.predict_proba(p_rna, p_wsi)
    return out


def load_test_predictions(ctx: ExperimentContext) -> pd.DataFrame:
    """Predicciones del conjunto de prueba independiente (N=134) de 07 con ``y_true`` entera; verifica antes el SHA-256 de la partición congelada."""
    ctx.verify_test_split()
    frame = pd.read_csv(ctx.root / TEST_PREDICTIONS)
    frame["y_true"] = frame["true_class"].map({c: i for i, c in enumerate(ctx.classes)}).astype(int)
    expected = set(ctx.test_patients)
    if set(frame["patient_id"]) != expected or len(frame) != len(expected):
        raise ValueError("final_test_patient_predictions.csv no contiene exactamente los pacientes del conjunto de prueba independiente")
    return frame.sort_values("patient_id").reset_index(drop=True)


def proba_columns(frame: pd.DataFrame, prefix: str, classes: list[str], oof: bool) -> np.ndarray:
    """Matriz de probabilidades n x K de un modelo (``rna``, ``wsi`` o ``mm``) en la tabla OOF (``rna_0``...) o en la del test (``prob_rna_<clase>``)."""
    cols = [f"{prefix}_{k}" for k in range(len(classes))] if oof else [f"prob_{prefix}_{c}" for c in classes]
    return frame[cols].to_numpy(dtype=float)
