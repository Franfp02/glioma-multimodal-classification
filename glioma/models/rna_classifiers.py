"""Clasificadores del torneo transcriptómico (Regresión Logística L2, SVM lineal/RBF y XGBoost) con CV interna.

Todos se construyen desde ``classifiers`` de ``config_rnaseq.yaml`` y se ajustan **solo con la partición de entrenamiento**. La rejilla se
optimiza con ``GridSearchCV`` (``inner_cv_folds`` = 5, ``StratifiedKFold`` con la semilla de la partición, ``roc_auc_ovr``) y
el mejor modelo (``refit``) predice las probabilidades multiclase de la partición de validación. Una muestra = un paciente, por lo que la
CV interna es a nivel de paciente. ``glioma/__init__`` precarga el ``libstdc++`` del entorno (necesario para importar XGBoost).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from xgboost import XGBClassifier

CLASSIFIERS: tuple[str, ...] = ("logistic_regression", "svm", "xgboost")
DISPLAY_NAMES: dict[str, str] = {"logistic_regression": "Reg. Logística L2", "svm": "SVM", "xgboost": "XGBoost"}


@dataclass
class ClassifierOutput:
    """Probabilidades de la partición de validación (columnas en el orden de las clases) y el ajuste de hiperparámetros."""

    proba: np.ndarray
    best_params: dict[str, Any]
    cv_score: float


def make_estimator(name: str, clf_cfg: dict[str, Any]) -> Any:
    """Estimador sin ajustar a partir de ``classifiers.<name>.init_params`` (XGBoost con 1 hilo: el paralelismo es de la rejilla)."""
    params = dict(clf_cfg[name]["init_params"])
    if name == "logistic_regression":
        return LogisticRegression(**params)
    if name == "svm":
        return SVC(**params)
    if name == "xgboost":
        return XGBClassifier(**params, n_jobs=1, tree_method="hist", verbosity=0)
    raise ValueError(f"Clasificador desconocido '{name}'; opciones {CLASSIFIERS}")


def prior_probabilities(y_train: np.ndarray, n_test: int, n_classes: int) -> np.ndarray:
    """Probabilidades constantes iguales a las prioridades de la partición de entrenamiento (firma vacía: sin información, AUROC = 0.5)."""
    prior = np.bincount(y_train, minlength=n_classes) / len(y_train)
    return np.tile(prior, (n_test, 1))


def fit_search(name: str, x_train: np.ndarray, y_train: np.ndarray, clf_cfg: dict[str, Any], seed: int,
               grid_n_jobs: int = 1) -> GridSearchCV:
    """Optimiza la rejilla con CV interna estratificada y devuelve el ``GridSearchCV`` reajustado (``refit``) sobre ``x_train``.

    Es el ajuste común del torneo y de los modelos finales: ``search.best_estimator_`` es el clasificador definitivo.

    Args:
        name: ``logistic_regression``, ``svm`` o ``xgboost``.
        x_train: Matriz estandarizada restringida a las variables del modelo.
        y_train: Etiquetas enteras.
        clf_cfg: Sección ``classifiers`` de la config.
        seed: Semilla (barajado de la CV interna).
        grid_n_jobs: Hilos de ``GridSearchCV``.
    """
    cv = StratifiedKFold(n_splits=clf_cfg["tournament"]["inner_cv_folds"], shuffle=True, random_state=seed)
    search = GridSearchCV(make_estimator(name, clf_cfg), clf_cfg[name]["param_grid"], scoring=clf_cfg["tournament"]["scoring"],
                          cv=cv, n_jobs=grid_n_jobs, refit=True, error_score="raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(x_train, y_train)
    return search


def fit_predict_proba(name: str, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, clf_cfg: dict[str, Any],
                      n_classes: int, seed: int, grid_n_jobs: int = 1) -> ClassifierOutput:
    """Optimiza la rejilla con CV interna en la partición de entrenamiento y predice partición de validación.

    Args:
        name: ``logistic_regression``, ``svm`` o ``xgboost``.
        x_train: Matriz estandarizada de la partición de entrenamiento restringida a las variables del modelo.
        y_train: Etiquetas enteras de la partición de entrenamiento.
        x_test: Matriz proyectada de la partición de validación con las mismas columnas.
        clf_cfg: Sección ``classifiers`` de la config.
        n_classes: Número de clases (orden de las columnas de salida).
        seed: Semilla de la partición (barajado de la CV interna).
        grid_n_jobs: Hilos de ``GridSearchCV``.
    """
    search = fit_search(name, x_train, y_train, clf_cfg, seed, grid_n_jobs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba = search.predict_proba(x_test)
    if proba.shape[1] != n_classes:
        raise RuntimeError(f"{name}: predict_proba devolvió {proba.shape[1]} columnas (esperadas {n_classes})")
    return ClassifierOutput(proba, dict(search.best_params_), float(search.best_score_))


def selected_columns(x: np.ndarray, indices: Sequence[int]) -> np.ndarray:
    """Submatriz con las columnas ``indices`` (firma de Stabl o sub-panel)."""
    return x[:, np.asarray(indices, dtype=int)]
