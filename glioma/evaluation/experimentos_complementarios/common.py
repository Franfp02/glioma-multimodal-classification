"""Contexto compartido, métricas y utilidades de formato de los experimentos complementarios.

Todos los experimentos leen artefactos ya guardados (particiones congeladas, predicciones de los torneos, tablas de ``results/`` y
representaciones de las láminas) y nunca reentrenan Stabl ni redes MIL. El conjunto de prueba independiente solo se usa para evaluar (nunca para ajustar) y su
suma de verificación SHA-256 se comprueba antes de leerlo, igual que en el script 07.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from glioma.data.development import read_patient_splits
from glioma.data.final_test_cohort import verify_sha256
from glioma.evaluation.calibration_metrics import brier_score, expected_calibration_error
from glioma.evaluation.classification_metrics import macro_ovr_metrics
from glioma.utils.config import load_config, resolve_paths

logger = logging.getLogger(__name__)
CLASS_COL, CENTRE_COL = "Clase_Molecular", "Centro_Secuenciacion"
SIX_METRICS: tuple[str, ...] = ("auroc", "balanced_accuracy", "f1_macro", "mcc", "brier", "ece")
LGG = "TCGA-LGG"


@dataclass
class ExperimentContext:
    """Configuración, rutas, particiones y metadatos de pacientes que comparten los experimentos.

    Attributes:
        root: Raíz del proyecto.
        cfg_g, cfg_r, cfg_m: ``config_global``, ``config_rnaseq`` y ``config_multimodal``.
        paths: Rutas absolutas de ``config_global.paths``.
        classes: Orden de las clases (código entero = posición).
        seed: Semilla maestra.
        patients: Tabla por ``patient_id`` con ``Clase_Molecular``, ``cohort_project``, ``tss_code``, ``split``, centro y ``y`` entera.
        partitions: 20 particiones congeladas (``partition_id``, ``repeat``, ``fold``, ``train_patients``, ``test_patients``; los últimos son los pacientes de la partición de validación).
        scratch: Carpeta de cachés intermedias (``scratch/experimentos_complementarios``).
        ece_bins: Número de intervalos del ECE.
        cache: Objetos compartidos entre experimentos (p. ej. tabla *out-of-fold*).
    """

    root: Path
    cfg_g: dict[str, Any]
    cfg_r: dict[str, Any]
    cfg_m: dict[str, Any]
    paths: dict[str, Path]
    classes: list[str]
    seed: int
    patients: pd.DataFrame
    partitions: list[dict[str, Any]]
    scratch: Path
    ece_bins: int
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def dev_patients(self) -> list[str]:
        """Pacientes de desarrollo (``split == 'train'``), ordenados."""
        return sorted(self.patients.index[self.patients["split"] == "train"])

    @property
    def test_patients(self) -> list[str]:
        """Pacientes del conjunto de prueba independiente (``split == 'test'``), ordenados."""
        return sorted(self.patients.index[self.patients["split"] == "test"])

    def verify_test_split(self) -> str:
        """Verifica el SHA-256 de ``patient_splits.csv`` contra el valor congelado (aborta con ``ValueError`` si difiere)."""
        expected = self.cfg_g["statistical_testing"]["external_test"]["patient_splits_sha256"]
        return verify_sha256(self.paths["processed_splits"], expected)


def build_context(root: Path) -> ExperimentContext:
    """Carga configuraciones, particiones congeladas y la tabla de pacientes (clase, proyecto, TSS, centro)."""
    cfg_g, cfg_r, cfg_m = load_config("global"), load_config("rnaseq"), load_config("multimodal")
    paths = resolve_paths(root, cfg_g)
    classes = list(cfg_g["project"]["classes"])
    splits = read_patient_splits(paths).set_index("patient_id")
    meta = pd.read_csv(paths["transcriptomics_metadata_csv"], dtype=str, keep_default_na=False).drop_duplicates("patient_id")
    meta = meta.set_index("patient_id")[[CENTRE_COL, "TSS"]]
    patients = splits[[cfg_g["project"]["target_variable"], "cohort_project", "tss_code", "split"]].rename(
        columns={cfg_g["project"]["target_variable"]: CLASS_COL}).join(meta, how="left")
    patients["y"] = patients[CLASS_COL].map({c: i for i, c in enumerate(classes)}).astype(int)
    manifest = json.loads(paths["tournament_partitions"].read_text(encoding="utf-8"))
    scratch = root / "scratch" / "experimentos_complementarios"
    scratch.mkdir(parents=True, exist_ok=True)
    return ExperimentContext(root, cfg_g, cfg_r, cfg_m, paths, classes, int(cfg_g["reproducibility"]["master_seed"]), patients,
                        manifest["partitions"], scratch, int(cfg_m["evaluation"]["ece_bins"]))



def metric_row(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """AUROC macro OvR, *balanced accuracy*, F1 macro, MCC, Brier multiclase y ECE (``NaN`` si falta alguna clase en ``y``)."""
    y, proba = np.asarray(y, dtype=int), np.asarray(proba, dtype=float)
    if len(np.unique(y)) < proba.shape[1]:
        return {k: float("nan") for k in SIX_METRICS}
    macro = macro_ovr_metrics(y, proba)
    return {"auroc": macro["auroc"], "balanced_accuracy": macro["balanced_accuracy"], "f1_macro": macro["f1_macro"], "mcc": macro["mcc"],
            "brier": brier_score(y, proba), "ece": expected_calibration_error(y, proba, n_bins)}


def stratified_bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    """Réplicas *bootstrap* estratificadas por clase (mismos índices para todos los modelos comparados)."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in np.unique(y)]
    return [np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in by_class]) for _ in range(n_boot)]


def bootstrap_ci(y: np.ndarray, proba: np.ndarray, indices: Sequence[np.ndarray], n_bins: int, level: float = 0.95,
                 n_jobs: int = 12) -> dict[str, tuple[float, float]]:
    """Intervalos percentil del *bootstrap* estratificado de las seis métricas para unas probabilidades dadas."""
    rows = Parallel(n_jobs=n_jobs)(delayed(metric_row)(y[i], proba[i], n_bins) for i in indices)
    frame = pd.DataFrame(rows)
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {m: (float(np.nanpercentile(frame[m], lo)), float(np.nanpercentile(frame[m], hi))) for m in SIX_METRICS}


def summarize_runs(rows: pd.DataFrame, by: Sequence[str], metrics: Sequence[str] = SIX_METRICS) -> pd.DataFrame:
    """Media y desviación típica (``ddof = 1``) de ``metrics`` agrupadas por ``by``, en columnas ``<m>_mean`` y ``<m>_sd``."""
    agg = rows.groupby(list(by), sort=False)[list(metrics)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s if s == 'mean' else 'sd'}" for m, s in agg.columns]
    return agg.reset_index()


def fmt(value: Any, digits: int = 4) -> str:
    """Formato compacto para el informe (notación científica para valores muy pequeños, ``NaN`` como ``n/d``)."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "n/d"
    if isinstance(value, (bool, np.bool_)):
        return "sí" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{value:.2e}" if value != 0 and abs(value) < 10 ** (-digits) else f"{value:.{digits}f}"
    return str(value)


def md_table(frame: pd.DataFrame, digits: int = 4, index: bool = False) -> str:
    """Tabla Markdown (sin dependencias externas) de ``frame``."""
    data = frame.reset_index() if index else frame
    header = "| " + " | ".join(str(c) for c in data.columns) + " |"
    rule = "|" + "|".join("---" for _ in data.columns) + "|"
    body = ["| " + " | ".join(fmt(v, digits) for v in row) + " |" for row in data.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *body])


def mean_sd(mean: float, sd: float, digits: int = 3) -> str:
    """``media ± sd`` formateado."""
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def save_table(frame: pd.DataFrame, ctx: ExperimentContext, name: str) -> Path:
    """Guarda ``frame`` en ``results/tables/experimentos_complementarios_<name>.csv``."""
    path = ctx.paths["tables_dir"] / f"experimentos_complementarios_{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def run_parallel(func: Callable[..., Any], jobs: Sequence[tuple], n_jobs: int = 12) -> list[Any]:
    """Ejecuta ``func(*args)`` para cada ``args`` en procesos (``loky``)."""
    return Parallel(n_jobs=n_jobs)(delayed(func)(*args) for args in jobs)


def per_class_counts(y: np.ndarray, classes: Sequence[str]) -> Mapping[str, int]:
    """Número de pacientes por clase."""
    return {c: int((np.asarray(y) == i).sum()) for i, c in enumerate(classes)}
