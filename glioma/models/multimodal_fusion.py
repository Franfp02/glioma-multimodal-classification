"""Fusión tardía calibrada de las probabilidades de los modelos unimodales (``CalibratedLogOpinionPool``).

El estimador es determinista, tiene solo tres parámetros y se ajusta en dos etapas sobre probabilidades *out-of-fold* de los modelos
ganadores del torneo (transcriptómico y histopatológico).

1. **Proyección a logits centrados** (*Centered Log-Ratio*, Aitchison, 1982). Para cada modalidad ``m`` el vector de probabilidades
   ``p_m`` del símplex se proyecta al hiperplano de suma nula,
   ``z_{m,c} = log(p_{m,c} + eps) - (1/K) sum_k log(p_{m,k} + eps)`` con ``eps = 1e-7``. Es invariante frente a reescalados positivos de
   ``p_m`` (la constante se cancela al centrar) y ``softmax(z_m) = p_m / sum(p_m)``.
2. **Escalado por temperatura y combinación log-lineal** (Guo et al., 2017; Genest y Zidek, 1986),
   ``s_mm = alpha * z_rna / T_rna + (1 - alpha) * z_wsi / T_wsi`` y ``p_mm = softmax(s_mm)``, con ``T_m = exp(theta_m) > 0`` y
   ``alpha`` en [0, 1]. Equivale a la media geométrica ponderada, normalizada, de las distribuciones ya calibradas
   ``q_m = softmax(z_m / T_m)``, es decir ``p_mm propto q_rna^alpha * q_wsi^(1 - alpha)``.
3. **Optimización en dos etapas** de la entropía cruzada multiclase ponderada por la frecuencia inversa de clase, calculada solo con los
   pacientes de ajuste de cada etapa, con ``scipy.optimize.minimize(method="L-BFGS-B")``. La etapa 1 calibra cada modalidad por
   separado desde ``theta_m = 0`` (``T_m = 1``), y la etapa 2 ajusta el peso único ``alpha`` desde 0.5 con las temperaturas fijadas.
   La entropía cruzada es convexa en ``1 / T_m`` y en ``alpha`` (log-sum-exp de funciones afines más un término lineal), y la
   parametrización ``theta_m`` solo garantiza ``T_m > 0``. Ambos problemas son de una dimensión y se resuelven con gradiente analítico.

Interfaz de inferencia (consumida por ``scripts/07_evaluate_final_models_test.py``): :meth:`CalibratedLogOpinionPool.predict_proba`
admite una sola modalidad (``None`` en la otra) y devuelve la predicción unimodal calibrada, y :meth:`save` y :meth:`load` guardan y cargan
los parámetros congelados en JSON.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from glioma.utils.atomic_io import write_json_atomic

EPSILON: float = 1e-7
SCHEMA_VERSION: int = 1
THETA_BOUNDS: tuple[float, float] = (-6.0, 6.0)      # T entre 2.5e-3 y 4.0e2; solo evita la divergencia con datos perfectamente separables


def clr_logits(proba: np.ndarray, epsilon: float = EPSILON) -> np.ndarray:
    """Logits centrados (CLR) de las filas de ``proba``: ``log(p + eps)`` menos su media por fila (suma nula).

    Raises:
        ValueError: Si ``proba`` no es una matriz 2D finita y no negativa.
    """
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2 or not np.isfinite(proba).all() or (proba < 0).any():
        raise ValueError("proba debe ser una matriz 2D finita y no negativa (pacientes x clases)")
    log_p = np.log(proba + epsilon)
    return log_p - log_p.mean(axis=1, keepdims=True)


def class_weights(y: np.ndarray, n_classes: int, sample_weight: np.ndarray) -> np.ndarray:
    """Pesos de clase por frecuencia inversa, ``n / (K * n_c)``, con los conteos ponderados por ``sample_weight``.

    Raises:
        ValueError: Si alguna clase no tiene pacientes de ajuste.
    """
    counts = np.bincount(y, weights=sample_weight, minlength=n_classes)
    if (counts <= 0).any():
        raise ValueError(f"Hay clases sin pacientes de ajuste (conteos ponderados {counts.tolist()})")
    return counts.sum() / (n_classes * counts)


def weighted_loss(scores: np.ndarray, y: np.ndarray, weights: np.ndarray) -> float:
    """Entropía cruzada multiclase media ponderada de ``softmax(scores)`` (``weights`` suma 1 tras normalizar)."""
    nll = logsumexp(scores, axis=1) - scores[np.arange(len(y)), y]
    return float(np.sum(weights * nll) / np.sum(weights))


@dataclass
class CalibratedLogOpinionPool:
    """Fusión tardía log-lineal con temperaturas por modalidad y peso modal ``alpha``.

    Attributes:
        theta_rna: Logaritmo de la temperatura transcriptómica (``T_rna = exp(theta_rna)``).
        theta_wsi: Logaritmo de la temperatura histopatológica.
        alpha: Peso de la modalidad transcriptómica en [0, 1] (el de la histopatológica es ``1 - alpha``).
        epsilon: Constante aditiva de ``log(p + eps)``.
        classes: Nombres de las clases en el orden de las columnas de las probabilidades.
        fit_info: Trazas del ajuste (pérdidas inicial y final de cada etapa, pesos de clase y avisos de frontera).
        theta_bounds: Cotas de ``theta_m`` en la etapa 1 (``fusion.calibrated_log_opinion_pool.optimizer`` de ``config_multimodal.yaml``).
    """

    theta_rna: float = 0.0
    theta_wsi: float = 0.0
    alpha: float = 0.5
    epsilon: float = EPSILON
    classes: tuple[str, ...] = ()
    fit_info: dict[str, Any] = field(default_factory=dict)
    theta_bounds: tuple[float, float] = THETA_BOUNDS

    @classmethod
    def from_config(cls, fusion_cfg: dict[str, Any], classes: Sequence[str]) -> "CalibratedLogOpinionPool":
        """Instancia sin ajustar con ``epsilon`` y las cotas de ``theta`` de ``fusion.calibrated_log_opinion_pool``.

        Raises:
            ValueError: Si la configuración fija otros valores iniciales que ``theta = 0`` y ``alpha = 0.5`` (formulación aprobada).
        """
        pool_cfg = fusion_cfg["calibrated_log_opinion_pool"]
        step1, step2 = pool_cfg["optimizer"]["step1_unimodal_calibration"], pool_cfg["optimizer"]["step2_modal_weight"]
        if float(step1["theta_initial"]) != 0.0 or float(step2["alpha_initial"]) != 0.5:
            raise ValueError("La formulación aprobada parte de theta = 0 (T = 1) y alpha = 0.5; revisa config_multimodal.yaml")
        bounds = tuple(float(b) for b in step1["theta_bounds"])
        return cls(epsilon=float(pool_cfg["epsilon"]), classes=tuple(classes), theta_bounds=(bounds[0], bounds[1]))

    @property
    def t_rna(self) -> float:
        """Temperatura de la modalidad transcriptómica."""
        return float(np.exp(self.theta_rna))

    @property
    def t_wsi(self) -> float:
        """Temperatura de la modalidad histopatológica."""
        return float(np.exp(self.theta_wsi))

    # ------------------------------------------------------------------ ajuste
    @staticmethod
    def fit_temperature(z: np.ndarray, y: np.ndarray, weights: np.ndarray, bounds: tuple[float, float] = THETA_BOUNDS
                        ) -> tuple[float, dict[str, Any]]:
        """Etapa 1: ``theta`` que minimiza la entropía cruzada de ``softmax(z / exp(theta))`` desde ``theta = 0``.

        Args:
            z: Logits centrados de una modalidad (pacientes x clases).
            y: Etiquetas enteras.
            weights: Peso por fila (producto del peso de clase y del peso de la fila).
            bounds: Cotas de ``theta``.

        Returns:
            ``(theta, trazas)``.
        """
        norm = weights / weights.sum()
        idx = np.arange(len(y))

        def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
            scores = z * np.exp(-theta[0])
            prob = softmax(scores, axis=1)
            nll = logsumexp(scores, axis=1) - scores[idx, y]
            grad = np.sum(norm * (scores[idx, y] - np.sum(prob * scores, axis=1)))       # d/dtheta, con ds/dtheta = -s
            return float(np.sum(norm * nll)), np.array([grad])

        result = minimize(objective, x0=np.zeros(1), jac=True, method="L-BFGS-B", bounds=[bounds])
        theta = float(result.x[0])
        return theta, {"loss_initial": objective(np.zeros(1))[0], "loss_final": float(result.fun), "converged": bool(result.success),
                       "at_bound": bool(theta <= bounds[0] + 1e-9 or theta >= bounds[1] - 1e-9)}

    @staticmethod
    def fit_alpha(a: np.ndarray, b: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[float, dict[str, Any]]:
        """Etapa 2: ``alpha`` en [0, 1] que minimiza la entropía cruzada de ``softmax(alpha * a + (1 - alpha) * b)`` desde 0.5.

        Args:
            a: Logits calibrados de la modalidad transcriptómica (``z_rna / T_rna``).
            b: Logits calibrados de la modalidad histopatológica (``z_wsi / T_wsi``).
            y: Etiquetas enteras.
            weights: Peso por fila.
        """
        norm = weights / weights.sum()
        idx = np.arange(len(y))
        diff = a - b

        def objective(alpha: np.ndarray) -> tuple[float, np.ndarray]:
            scores = alpha[0] * a + (1.0 - alpha[0]) * b
            prob = softmax(scores, axis=1)
            nll = logsumexp(scores, axis=1) - scores[idx, y]
            grad = np.sum(norm * (np.sum(prob * diff, axis=1) - diff[idx, y]))
            return float(np.sum(norm * nll)), np.array([grad])

        result = minimize(objective, x0=np.array([0.5]), jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)])
        alpha = float(result.x[0])
        return alpha, {"loss_initial": objective(np.array([0.5]))[0], "loss_final": float(result.fun), "converged": bool(result.success),
                       "at_bound": bool(alpha <= 1e-9 or alpha >= 1.0 - 1e-9)}

    def fit(self, p_rna: np.ndarray, p_wsi: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None,
            class_balance: bool = True) -> "CalibratedLogOpinionPool":
        """Ajusta ``(T_rna, T_wsi, alpha)`` en dos etapas con probabilidades ``out-of-fold`` alineadas fila a fila.

        Args:
            p_rna: Probabilidades transcriptómicas (n x K).
            p_wsi: Probabilidades histopatológicas (n x K).
            y: Etiquetas enteras 0..K-1.
            sample_weight: Peso de cada fila (por defecto uniforme). En el ajuste definitivo, cada paciente aparece 4 veces con
                peso total 1/N.
            class_balance: Si es ``True`` pondera por la frecuencia inversa de clase de los pacientes de ajuste (el valor por defecto
                y el que usa el pipeline). ``False`` queda reservado a las pruebas de recuperación de parámetros con etiquetas blandas.

        Raises:
            ValueError: Si las formas no coinciden, hay valores no válidos o falta alguna clase entre los pacientes de ajuste.
        """
        p_rna, p_wsi, y = np.asarray(p_rna, dtype=np.float64), np.asarray(p_wsi, dtype=np.float64), np.asarray(y, dtype=int)
        if p_rna.shape != p_wsi.shape or p_rna.shape[0] != len(y) or len(y) == 0:
            raise ValueError(f"Formas incompatibles: p_rna {p_rna.shape}, p_wsi {p_wsi.shape}, y {y.shape}")
        n_classes = p_rna.shape[1]
        if y.min() < 0 or y.max() >= n_classes:
            raise ValueError(f"Las etiquetas deben estar en 0..{n_classes - 1}")
        rows = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        if rows.shape != y.shape or (rows <= 0).any():
            raise ValueError("sample_weight debe ser positivo y tener una entrada por fila")
        cls_w = class_weights(y, n_classes, rows) if class_balance else np.ones(n_classes)
        weights = rows * cls_w[y]
        z_rna, z_wsi = clr_logits(p_rna, self.epsilon), clr_logits(p_wsi, self.epsilon)
        self.theta_rna, info_rna = self.fit_temperature(z_rna, y, weights, self.theta_bounds)
        self.theta_wsi, info_wsi = self.fit_temperature(z_wsi, y, weights, self.theta_bounds)
        self.alpha, info_alpha = self.fit_alpha(z_rna / self.t_rna, z_wsi / self.t_wsi, y, weights)
        self.fit_info = {"step1_rna": info_rna, "step1_wsi": info_wsi, "step2_alpha": info_alpha, "class_weights": cls_w.tolist(),
                         "n_rows": int(len(y)), "class_balance": bool(class_balance)}
        for name, info in (("T_rna", info_rna), ("T_wsi", info_wsi), ("alpha", info_alpha)):
            if info["at_bound"] or not info["converged"]:
                warnings.warn(f"El ajuste de {name} terminó en la frontera o sin converger ({info}); revisa las probabilidades de entrada",
                              RuntimeWarning, stacklevel=2)
        return self

    # --------------------------------------------------------------- inferencia
    def predict_proba(self, p_rna: Optional[np.ndarray] = None, p_wsi: Optional[np.ndarray] = None) -> np.ndarray:
        """Probabilidades fusionadas, o calibradas de una sola modalidad si la otra es ``None``.

        Args:
            p_rna: Probabilidades transcriptómicas (n x K) o ``None``.
            p_wsi: Probabilidades histopatológicas (n x K) o ``None``.

        Raises:
            ValueError: Si ambas son ``None`` o sus formas no coinciden.
        """
        if p_rna is None and p_wsi is None:
            raise ValueError("Se necesita al menos una modalidad")
        if p_rna is not None and p_wsi is not None:
            z_rna, z_wsi = clr_logits(p_rna, self.epsilon), clr_logits(p_wsi, self.epsilon)
            if z_rna.shape != z_wsi.shape:
                raise ValueError(f"Las modalidades deben tener la misma forma: {z_rna.shape} frente a {z_wsi.shape}")
            return softmax(self.alpha * z_rna / self.t_rna + (1.0 - self.alpha) * z_wsi / self.t_wsi, axis=1)
        if p_rna is not None:
            return softmax(clr_logits(p_rna, self.epsilon) / self.t_rna, axis=1)
        return softmax(clr_logits(p_wsi, self.epsilon) / self.t_wsi, axis=1)

    # -------------------------------------------------------------- guardado y carga
    def to_dict(self) -> dict[str, Any]:
        """Parámetros congelados en un diccionario serializable (sin dependencias de PyTorch)."""
        return {"schema_version": SCHEMA_VERSION, "model": "CalibratedLogOpinionPool", "epsilon": self.epsilon,
                "classes": list(self.classes), "theta_bounds": list(self.theta_bounds), "theta_rna": self.theta_rna, "theta_wsi": self.theta_wsi, "T_rna": self.t_rna,
                "T_wsi": self.t_wsi, "alpha": self.alpha, "fit_info": self.fit_info}

    def save(self, path: Path) -> Path:
        """Guarda los parámetros en JSON de forma atómica."""
        return write_json_atomic(self.to_dict(), Path(path))

    @classmethod
    def load(cls, path: Path) -> "CalibratedLogOpinionPool":
        """Carga los parámetros de un JSON escrito por :meth:`save`.

        Raises:
            ValueError: Si el archivo no corresponde a este modelo o a esta versión del esquema, o ``alpha`` queda fuera de [0, 1].
        """
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("model") != "CalibratedLogOpinionPool" or data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{path} no es un CalibratedLogOpinionPool con schema_version {SCHEMA_VERSION}")
        if not 0.0 <= data["alpha"] <= 1.0:
            raise ValueError(f"alpha fuera de [0, 1]: {data['alpha']}")
        return cls(float(data["theta_rna"]), float(data["theta_wsi"]), float(data["alpha"]), float(data["epsilon"]),
                   tuple(data["classes"]), dict(data.get("fit_info", {})), tuple(data.get("theta_bounds", THETA_BOUNDS)))


def geometric_pool(q_rna: np.ndarray, q_wsi: np.ndarray, alpha: float) -> np.ndarray:
    """Media geométrica ponderada normalizada ``q_rna^alpha * q_wsi^(1 - alpha)`` (forma equivalente de la combinación log-lineal)."""
    pooled = np.power(q_rna, alpha) * np.power(q_wsi, 1.0 - alpha)
    return pooled / pooled.sum(axis=1, keepdims=True)


def validate_probabilities(proba: np.ndarray, name: str, n_classes: Sequence[str] | int, atol: float = 1e-6) -> np.ndarray:
    """Comprueba que ``proba`` es (n x K) con filas que suman 1 y valores en [0, 1]; devuelve la matriz como ``float64``."""
    k = n_classes if isinstance(n_classes, int) else len(n_classes)
    proba = np.asarray(proba, dtype=np.float64)
    if proba.ndim != 2 or proba.shape[1] != k or (proba < -atol).any() or (proba > 1 + atol).any() \
            or not np.allclose(proba.sum(axis=1), 1.0, atol=atol):
        raise ValueError(f"{name}: las probabilidades deben ser (n x {k}) con filas en el símplex")
    return proba
