"""Variantes de Stabl del torneo (Lasso y Adaptive Lasso) con inyección de variables artificiales configurable.

Envoltorio sobre ``references/Stabl`` (``stabl.Stabl``; nunca se modifica ese repositorio):

* **Lasso**: ``LogisticRegression(penalty='l1')``; **Adaptive Lasso**: :class:`MulticlassALogitLasso`. El ``ALogitLasso`` de Stabl solo admite ``coef_`` 1-D (binario): con 3
  clases ``X / weights`` falla por *broadcasting*, de modo que aquí los pesos usan la norma L1 por gen entre clases
  (``norm_order=1``, la misma agregación que ``SelectFromModel`` aplica a ``coef_`` 2-D).
* La rejilla de lambdas es la del modo ``"auto"`` de Stabl (``C`` en ``[min_C, 100 min_C]``, ``min_C = l1_min_c``), calculada
  sobre la matriz real de la partición de entrenamiento; así se honra el ``n_lambda`` de la config.
* :class:`CachedDecoyStabl` genera las variables artificiales una sola vez por partición y las reutiliza en las 2 variantes: así
  compiten con las **mismas variables artificiales** (diseño pareado).

Variables artificiales: el envoltorio ejecuta la inyección de controles sintéticos según lo especificado en ``stabl.common_params``
de ``config_rnaseq.yaml`` (``artificial_type``, ``artificial_proportion``, ``n_bootstraps`` y ``fdr_threshold_range``), que se lee en
cada llamada a :func:`fit_stabl`. El módulo no fija ningún tipo de variables artificiales.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")  # noqa: E402  (headless; antes de que ``stabl`` importe pyplot)
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from stabl.adaptive import ALogitLasso  # noqa: E402
from stabl.stabl import Stabl  # noqa: E402
from stabl.utils import auto_mode_lambda_grid  # noqa: E402

logger = logging.getLogger(__name__)

VARIANTS: tuple[str, ...] = ("lasso", "adaptive_lasso")


class MulticlassALogitLasso(ALogitLasso):
    """Adaptive Lasso logístico con ``coef_`` multiclase (pesos por gen con la norma L1 entre clases)."""

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> "MulticlassALogitLasso":
        """Ajusta ``n_iter_lasso`` rondas de L1 reponderando cada gen por ``1 / (2 sqrt(||beta_g||_1) + eps)``."""
        weights = np.ones(X.shape[1])
        for _ in range(self.n_iter_lasso):
            super(ALogitLasso, self).fit(X / weights, y)
            self.coef_ = self.coef_ / weights
            weights = 1.0 / (2.0 * np.sqrt(np.abs(self.coef_).sum(axis=0)) + np.finfo(float).eps)
        return self


class CachedDecoyStabl(Stabl):
    """``Stabl`` que reutiliza las variables artificiales generadas para la misma matriz ``X`` (``decoy_cache`` compartido)."""

    decoy_cache: Optional[dict] = None

    def _make_artificial_features(self, X: np.ndarray, artificial_type: str, nb_noise: int, random_state: Any = None) -> np.ndarray:
        """Genera (o recupera de la caché) las variables artificiales y las concatena a ``X``."""
        if self.decoy_cache is None:
            return super()._make_artificial_features(X, artificial_type, nb_noise, random_state)
        digest = hashlib.blake2b(np.ascontiguousarray(X).tobytes(), digest_size=16).hexdigest()
        key = (digest, artificial_type, nb_noise, random_state)
        if key not in self.decoy_cache:
            out = super()._make_artificial_features(X, artificial_type, nb_noise, random_state)
            self.decoy_cache[key] = (self.X_artificial_, self.noise_group)
            return out
        self.X_artificial_, self.noise_group = self.decoy_cache[key]
        return np.concatenate([X, self.X_artificial_], axis=1)


@dataclass
class StablResult:
    """Resultado de una variante de Stabl en una partición."""

    variant: str
    selected: np.ndarray           # índices de las columnas seleccionadas (sobre los genes de la partición de entrenamiento)
    theta: float                   # umbral adaptativo (frecuencia mínima) que minimiza FDP+
    min_fdp_plus: float            # FDP+ mínimo alcanzado
    max_scores: np.ndarray         # máximo sobre lambda de la frecuencia de selección por gen
    n_lambda_points: int
    seconds: float
    model: Any = field(default=None, repr=False, compare=False)  # ``Stabl`` ajustado (solo con ``keep_model=True``)

    @property
    def n_selected(self) -> int:
        """Cardinal de la firma (sparsity)."""
        return int(len(self.selected))


def build_base_estimator(variant: str, stabl_cfg: dict[str, Any]) -> Any:
    """Estimador base de la variante: ``base_estimator`` de la config + sobrescrituras de ``variants.<v>.estimator``."""
    vcfg = stabl_cfg["variants"][variant]
    params = {**stabl_cfg["base_estimator"], **vcfg.get("estimator", {}), "penalty": vcfg["penalty"]}
    if variant == "adaptive_lasso":
        return MulticlassALogitLasso(n_iter_lasso=vcfg["n_iter_lasso"], **params)
    return LogisticRegression(**params)


def build_lambda_grid(variant: str, x: np.ndarray, y: np.ndarray, stabl_cfg: dict[str, Any]) -> Any:
    """Rejilla ``auto`` de Stabl (``C`` desde ``min_C`` hasta ``100 min_C``) con el ``n_lambda`` configurado."""
    vcfg = stabl_cfg["variants"][variant]
    return auto_mode_lambda_grid(x, y, "classification", None, int(vcfg["n_lambda"]))


def fit_stabl(variant: str, x: np.ndarray, y: np.ndarray, stabl_cfg: dict[str, Any], cache: Optional[dict] = None,
              n_jobs: Optional[int] = None, keep_model: bool = False) -> StablResult:
    """Ajusta Stabl sobre la partición de entrenamiento con las variables artificiales que indica ``stabl_cfg`` y devuelve la firma y el umbral ``theta``.

    El tipo de variables artificiales (``stabl.common_params.artificial_type``) se toma de la configuración sin ningún valor por defecto.

    Args:
        variant: ``lasso`` o ``adaptive_lasso``.
        x: Matriz de entrenamiento estandarizada (muestras x genes retenidos).
        y: Etiquetas enteras.
        stabl_cfg: Sección ``stabl`` de ``config_rnaseq.yaml``.
        cache: Diccionario compartido entre variantes de la misma partición (variables artificiales idénticas).
        n_jobs: Hilos de joblib; por defecto ``stabl.common_params.n_jobs``.
        keep_model: Conserva el ``Stabl`` ajustado en ``StablResult.model`` (diagnósticos del modelo definitivo; el torneo no lo usa).
    """
    if variant not in VARIANTS:
        raise ValueError(f"Variante desconocida '{variant}'; opciones {VARIANTS}")
    common = stabl_cfg["common_params"]
    start, stop, step = common["fdr_threshold_range"]
    grid = build_lambda_grid(variant, x, y, stabl_cfg)
    model = CachedDecoyStabl(
        base_estimator=build_base_estimator(variant, stabl_cfg), lambda_grid=grid, n_bootstraps=int(common["n_bootstraps"]),
        artificial_type=common["artificial_type"], artificial_proportion=common["artificial_proportion"],
        sample_fraction=common["sample_fraction"], replace=common["replace"], fdr_threshold_range=np.arange(start, stop, step),
        n_jobs=n_jobs if n_jobs is not None else common.get("n_jobs", -1), random_state=common["random_state"])
    model.decoy_cache = cache
    t0 = time.perf_counter()
    model.fit(x, y)
    selected = np.flatnonzero(model.get_support())
    result = StablResult(variant, selected, float(model.fdr_min_threshold_), float(model.min_fdr_),
                         np.max(model.stabl_scores_, axis=1), int(model.stabl_scores_.shape[1]), time.perf_counter() - t0,
                         model if keep_model else None)
    logger.info("Stabl %s: |S|=%d, theta=%.2f, FDP+min=%.3f (%.0f s)", variant, result.n_selected, result.theta,
                result.min_fdp_plus, result.seconds)
    return result
