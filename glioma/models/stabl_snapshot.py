"""Instantánea persistente de un ``Stabl`` ajustado (puntuaciones de estabilidad, variables artificiales y curva FDP+).

El ajuste definitivo de Stabl cuesta horas; sus figuras (curva FDP+(t), *stability paths*) solo necesitan unos pocos arrays.
Se guardan en ``stabl_diagnostics.npz`` (sin *pickle*) y se reconstruye un :class:`stabl.stabl.Stabl` con exactamente los
atributos que leen las funciones nativas de ``references/Stabl`` (``plot_fdr_graph``, ``plot_stabl_path``), de modo que las
figuras se pueden regenerar sin reentrenar y siempre pasan por el mismo camino de código.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (headless; antes de que ``stabl`` importe pyplot)
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from stabl.stabl import Stabl  # noqa: E402

from glioma.utils.atomic_io import atomic_path  # noqa: E402

SNAPSHOT_NAME = "stabl_diagnostics.npz"


def snapshot_arrays(model: Stabl) -> dict[str, Any]:
    """Arrays mínimos de un ``Stabl`` ajustado con variables artificiales (``artificial_type`` distinto de ``None``).

    Raises:
        ValueError: Si el modelo no tiene variables artificiales (no hay FDP+) o la rejilla de regularización no es solo ``C``.
    """
    if model.artificial_type is None or model.FDRs_ is None:
        raise ValueError("El Stabl no se ajustó con variables artificiales: no hay curva FDP+ que guardar")
    grid = model.fitted_lambda_grid_
    if set(grid) != {"C"}:
        raise ValueError(f"Solo se admite una rejilla 'C' (la de Stabl con LogisticRegression); recibido {sorted(grid)}")
    return {"stabl_scores": np.asarray(model.stabl_scores_, dtype=np.float64),
            "stabl_scores_artificial": np.asarray(model.stabl_scores_artificial_, dtype=np.float64),
            "fdr_threshold_range": np.asarray(model.fdr_threshold_range, dtype=np.float64),
            "fdp_plus": np.asarray(model.FDRs_, dtype=np.float64), "lambda_c": np.asarray(grid["C"], dtype=np.float64),
            "min_fdp_plus": float(model.min_fdr_), "theta": float(model.fdr_min_threshold_),
            "artificial_type": str(model.artificial_type), "artificial_proportion": float(model.artificial_proportion),
            "n_bootstraps": int(model.n_bootstraps)}


def save_snapshot(model: Stabl, path: Path) -> Path:
    """Guarda la instantánea comprimida de forma atómica (``tmp`` + ``os.replace``)."""
    with atomic_path(path) as tmp, open(tmp, "wb") as fh:
        np.savez_compressed(fh, **snapshot_arrays(model))
    return Path(path)


def load_snapshot(path: Path) -> Stabl:
    """Reconstruye un ``Stabl`` "ajustado" (solo atributos de diagnóstico) a partir de ``stabl_diagnostics.npz``."""
    with np.load(Path(path), allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    model = Stabl(base_estimator=LogisticRegression(penalty="l1", solver="liblinear"), lambda_grid={"C": arrays["lambda_c"]},
                  n_bootstraps=int(arrays["n_bootstraps"]), artificial_type=str(arrays["artificial_type"]),
                  artificial_proportion=float(arrays["artificial_proportion"]), fdr_threshold_range=arrays["fdr_threshold_range"])
    model.stabl_scores_ = arrays["stabl_scores"]
    model.stabl_scores_artificial_ = arrays["stabl_scores_artificial"]
    model.FDRs_ = arrays["fdp_plus"].tolist()
    model.min_fdr_ = float(arrays["min_fdp_plus"])
    model.fdr_min_threshold_ = float(arrays["theta"])
    model.fitted_lambda_grid_ = {"C": arrays["lambda_c"]}
    model.explore_threshold = None
    return model
