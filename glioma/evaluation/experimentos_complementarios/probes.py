"""Regresión logística regularizada con selección interna de ``C`` para los modelos de referencia lineales.

Todo el ajuste (estandarización y ``C``) usa únicamente las filas de entrenamiento que se pasan; las filas de prueba solo se proyectan.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DEFAULT_CS: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def fit_predict_logreg(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, n_classes: int, seed: int, cs: Sequence[float] = DEFAULT_CS,
                       cv_folds: int = 5, scale: bool = True, class_weight: Optional[str] = "balanced") -> np.ndarray:
    """Probabilidades (n_test x n_classes) de una regresión logística multinomial L2 con ``C`` elegido por validación cruzada interna (log-loss).

    Args:
        x_train, y_train: Datos de entrenamiento (etiquetas enteras en ``0..n_classes-1``).
        x_test: Datos a predecir.
        n_classes: Número de columnas de la salida (las clases ausentes del entrenamiento reciben probabilidad 0).
        seed: Semilla de la validación cruzada interna.
        cs: Rejilla de ``C`` (inverso de la regularización).
        cv_folds: Particiones internas (se reducen al tamaño de la clase más pequeña).
        scale: Si ``True``, estandariza las columnas con la media y la desviación estándar del entrenamiento.
        class_weight: ``"balanced"`` (como los clasificadores del torneo) o ``None``.
    """
    x_train, x_test = np.asarray(x_train, dtype=np.float64), np.asarray(x_test, dtype=np.float64)
    if scale:
        scaler = StandardScaler().fit(x_train)
        x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)
    present, counts = np.unique(y_train, return_counts=True)
    folds = min(cv_folds, int(counts.min()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if len(present) < 2:
            proba = np.zeros((len(x_test), n_classes))
            proba[:, present[0]] = 1.0
            return proba
        if folds >= 2:
            clf = LogisticRegressionCV(Cs=list(cs), cv=StratifiedKFold(folds, shuffle=True, random_state=seed), scoring="neg_log_loss", max_iter=500,
                                       class_weight=class_weight, n_jobs=1, refit=True)
        else:
            clf = LogisticRegression(C=1.0, max_iter=500, class_weight=class_weight)
        clf.fit(x_train, y_train)
    proba = np.zeros((len(x_test), n_classes))
    proba[:, clf.classes_] = clf.predict_proba(x_test)
    return proba
