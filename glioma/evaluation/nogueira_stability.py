"""Coeficiente de estabilidad de Nogueira et al. (JMLR 2018) y contraste asintótico entre dos algoritmos.

Implementación en NumPy/SciPy puro (sin dependencias nuevas) de la Definición 4 (estimador de estabilidad), el Teorema 7
(varianza asintótica, Apéndice B.5) y el Teorema 9 (contraste de igualdad de estabilidad de dos algoritmos).

Notación. ``Z`` es la matriz binaria de selección ``(M, d)``: ``Z[i, f] = 1`` si la variable ``f`` está en la firma de la
réplica ``i``. ``k_i`` es el tamaño de la firma ``i``, ``k_bar`` su media y ``p_f`` la frecuencia de selección de ``f``.

* Definición 4. ``Phi = 1 - mean_f(s_f^2) / ((k_bar/d) (1 - k_bar/d))`` con ``s_f^2 = M/(M-1) p_f (1 - p_f)``.
* Teorema 7. ``v(Phi) = 4/M^2 * sum_i (Phi_i - mean(Phi_i))^2`` con
  ``Phi_i = [ (1/d) sum_f z_if p_f - k_i k_bar / d^2 + Phi/2 (2 k_bar k_i/d^2 - k_i/d - k_bar/d + 1) ] / ((k_bar/d)(1 - k_bar/d))``.
* Teorema 9. ``T_M = (Phi_2 - Phi_1) / sqrt(v_1 + v_2)`` ~ N(0, 1) bajo ``H0: Phi_1 = Phi_2``; p bilateral ``2 (1 - Phi_norm(|T_M|))``.

Nota sobre la varianza. La expresión de ``Phi_i`` anterior es la del artículo: el factor ``1/d`` solo multiplica los dos
primeros términos del corchete y el término de ``Phi/2`` no se divide por ``d``. Si se divide también ese tercer término
por ``d`` la varianza deja de coincidir con la varianza empírica de ``Phi`` obtenida por
remuestreo (``tests/test_nogueira_stability.py`` lo comprueba frente a un *bootstrap*), por lo que se usa la versión del artículo.

Extensión (no es parte del Teorema 9). Si ambos algoritmos se evalúan sobre las MISMAS ``M`` réplicas, sus estimaciones están
correlacionadas. Los términos ``Phi_i`` permiten estimar la covarianza ``4/M^2 sum_i (Phi_i^(1) - m_1)(Phi_i^(2) - m_2)`` y un
estadístico pareado ``T_pair = (Phi_2 - Phi_1) / sqrt(v_1 + v_2 - 2 cov)``. Se devuelve como análisis de sensibilidad.

LIMITACIONES TÉCNICAS Y BIOLÓGICAS
----------------------------------
1. **Independencia entre variables.** El modelo nulo de Nogueira (cada gen se selecciona de forma independiente con
   probabilidad ``k_bar/d``) asume características independientes. En RNA-Seq existe una estructura de coexpresión fuerte (en
   la cohorte, el 3.84 % de las parejas de genes tiene ``|r| >= 0.5``). Si un algoritmo elige el gen A en una partición y el
   gen B, correlacionado con A, en otra, la métrica lo penaliza como inestabilidad aunque la señal biológica capturada sea la
   misma. Esto afecta especialmente a las firmas muy dispersas y a los *Knockoffs*, que tienden a retener un único
   representante por módulo. El coeficiente es, por tanto, una cota conservadora de la estabilidad biológica; la estabilidad a
   nivel de módulo o de vía exigiría una versión que incorpore la matriz de similitud entre genes (Nogueira et al., Sec. 5).
2. **Universo ``d``.** El coeficiente es invariante al tamaño de la firma ``k_bar`` (se normaliza por su valor esperado bajo
   el modelo nulo), pero depende de ``d``, el número de genes que cada algoritmo podía elegir. En el torneo el universo de cada
   partición es el resultado de ``filterByExpr`` sobre su partición de entrenamiento (≈19 100-19 230 genes) y no es idéntico entre
   particiones. Se usa un ``d`` común (mediana) y se informa un análisis de sensibilidad a ``d``. Una elección incorrecta
   (p. ej. contar los genes eliminados por el filtro) modifica el nivel absoluto de ``Phi`` y puede alterar la significación.
3. **Validez asintótica.** El Teorema 9 es un resultado asintótico en ``M`` y exige réplicas independientes e idénticamente
   distribuidas. Con ``M = 20`` la aproximación normal es solo orientativa y las varianzas estimadas son inestables.
4. **Réplicas no independientes.** Las 20 particiones son 5 particiones x 4 repeticiones sobre los mismos 532 pacientes: dos
   conjuntos de entrenamiento comparten alrededor del 60-75 % de los pacientes. La varianza de ``Phi`` se subestima y los
   valores p son optimistas, en la línea de la cautela ya aplicada a Friedman y Wilcoxon.
5. **Dependencia entre algoritmos.** El Teorema 9 supone muestras independientes de ``Z_1`` y ``Z_2``. Aquí comparten
   particiones (y las mismas variables artificiales por partición), de modo que la covarianza positiva hace conservador el contraste no
   pareado. El estadístico pareado de la extensión cuantifica ese efecto.
6. **Firmas degeneradas.** ``Phi`` no está definido si ``k_bar = 0`` o ``k_bar = d`` (firmas siempre vacías o completas).
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
from scipy.stats import norm

__all__ = ["build_selection_matrix", "compute_nogueira_stability", "compare_nogueira_stabilities", "influence_terms"]

Z_CRITICAL_95: float = 1.959963984540054


def _validate(Z: np.ndarray) -> np.ndarray:
    """Comprueba que ``Z`` es binaria ``(M >= 2, d >= 2)`` con ``0 < k_bar < d`` y la devuelve como ``float64``."""
    Z = np.asarray(Z)
    if Z.ndim != 2:
        raise ValueError(f"Z debe ser una matriz (M, d); forma recibida {Z.shape}")
    if Z.shape[0] < 2 or Z.shape[1] < 2:
        raise ValueError(f"Se necesitan M >= 2 réplicas y d >= 2 variables; forma {Z.shape}")
    if not np.isin(Z, (0, 1)).all():
        raise ValueError("Z solo puede contener 0 y 1")
    Z = Z.astype(np.float64)
    k_bar = Z.sum(axis=1).mean()
    if not 0.0 < k_bar < Z.shape[1]:
        raise ValueError(f"Estabilidad no definida: k_bar = {k_bar} fuera de (0, d = {Z.shape[1]})")
    return Z


def influence_terms(Z: np.ndarray) -> tuple[float, np.ndarray]:
    """Estimador ``Phi`` (Definición 4) y términos ``Phi_i`` de la varianza asintótica (Teorema 7).

    Args:
        Z: Matriz binaria de selección ``(M, d)``.

    Returns:
        ``(phi, phi_i)`` con ``phi_i`` de longitud ``M``.
    """
    Z = _validate(Z)
    n_rep, d = Z.shape
    k_i = Z.sum(axis=1)
    k_bar = float(k_i.mean())
    p_f = Z.mean(axis=0)
    denom = (k_bar / d) * (1.0 - k_bar / d)
    s2 = n_rep / (n_rep - 1.0) * p_f * (1.0 - p_f)
    phi = float(1.0 - s2.mean() / denom)
    third = 0.5 * phi * (2.0 * k_bar * k_i / d**2 - k_i / d - k_bar / d + 1.0)
    phi_i = ((Z @ p_f) / d - k_i * k_bar / d**2 + third) / denom
    return phi, phi_i


def _variance(phi_i: np.ndarray) -> float:
    """Varianza asintótica ``4/M^2 sum_i (Phi_i - media)^2`` (Teorema 7)."""
    return float(4.0 / phi_i.size**2 * np.sum((phi_i - phi_i.mean()) ** 2))


def compute_nogueira_stability(Z: np.ndarray) -> tuple[float, float]:
    """Estabilidad de Nogueira y su varianza asintótica.

    Args:
        Z: Matriz binaria de selección ``(M, d)``.

    Returns:
        ``(phi_hat, v_phi_hat)``.
    """
    phi, phi_i = influence_terms(Z)
    return phi, _variance(phi_i)


def compare_nogueira_stabilities(Z1: np.ndarray, Z2: np.ndarray, alpha: float = 0.05) -> dict[str, Any]:
    """Contraste de ``H0: Phi_1 = Phi_2`` (Teorema 9) con ``T_M = (Phi_2 - Phi_1) / sqrt(v_1 + v_2)``.

    Args:
        Z1: Selección del algoritmo 1, ``(M1, d)``.
        Z2: Selección del algoritmo 2, ``(M2, d)`` con el mismo ``d``.
        alpha: Nivel de significación bilateral.

    Returns:
        Diccionario con ``phi_1``, ``phi_2``, ``var_1``, ``var_2``, ``delta_phi``, ``t_statistic``, ``p_value``,
        ``reject_h0`` e intervalos de confianza al 95 %. Si ``M1 == M2`` incluye además la extensión pareada
        (``cov_12``, ``t_paired``, ``p_paired``, ``reject_h0_paired``).
    """
    Z1, Z2 = _validate(Z1), _validate(Z2)
    if Z1.shape[1] != Z2.shape[1]:
        raise ValueError(f"Ambos algoritmos deben compartir el universo d: {Z1.shape[1]} != {Z2.shape[1]}")
    phi1, phi_i1 = influence_terms(Z1)
    phi2, phi_i2 = influence_terms(Z2)
    v1, v2 = _variance(phi_i1), _variance(phi_i2)
    out: dict[str, Any] = {"phi_1": phi1, "phi_2": phi2, "var_1": v1, "var_2": v2, "delta_phi": phi2 - phi1, "alpha": alpha,
                           "ci95_1": (phi1 - Z_CRITICAL_95 * v1**0.5, phi1 + Z_CRITICAL_95 * v1**0.5),
                           "ci95_2": (phi2 - Z_CRITICAL_95 * v2**0.5, phi2 + Z_CRITICAL_95 * v2**0.5)}
    out.update(_test(phi2 - phi1, v1 + v2, alpha, ""))
    if Z1.shape[0] == Z2.shape[0]:
        m = Z1.shape[0]
        cov = float(4.0 / m**2 * np.sum((phi_i1 - phi_i1.mean()) * (phi_i2 - phi_i2.mean())))
        paired = _test(phi2 - phi1, v1 + v2 - 2.0 * cov, alpha, "_paired")
        out.update({"cov_12": cov, **paired})
    return out


def _test(delta: float, variance: float, alpha: float, tag: str) -> dict[str, Any]:
    """Estadístico normal, valor p bilateral e indicador de rechazo a nivel ``alpha`` (NaN si la varianza no es positiva).

    El argumento ``tag`` es ``""`` para el Teorema 9 y ``"_paired"`` para la extensión pareada.
    """
    t_key, p_key, r_key = ("t_statistic", "p_value", "reject_h0") if not tag else ("t_paired", "p_paired", "reject_h0_paired")
    if not variance > 0.0:
        return {t_key: float("nan"), p_key: float("nan"), r_key: False}
    t_stat = delta / variance**0.5
    p_value = float(2.0 * norm.sf(abs(t_stat)))
    return {t_key: float(t_stat), p_key: p_value, r_key: bool(p_value < alpha)}


def build_selection_matrix(signatures: Sequence[Iterable[str]], d: int) -> np.ndarray:
    """Matriz binaria ``(M, d)`` a partir de las firmas de cada réplica.

    Las columnas de genes nunca seleccionados son ceros y no influyen en ``Phi`` salvo a través de ``d``, por lo que basta
    asignar columnas a los genes seleccionados al menos una vez y rellenar con ceros hasta ``d``.

    Args:
        signatures: Una colección de identificadores génicos por réplica.
        d: Tamaño del universo de genes evaluables.

    Raises:
        ValueError: Si hay más genes distintos seleccionados que ``d``.
    """
    genes = sorted({g for sig in signatures for g in sig})
    if len(genes) > d:
        raise ValueError(f"d = {d} es menor que el número de genes distintos seleccionados ({len(genes)})")
    index = {g: i for i, g in enumerate(genes)}
    Z = np.zeros((len(signatures), d), dtype=np.int8)
    for row, sig in enumerate(signatures):
        for gene in set(sig):
            Z[row, index[gene]] = 1
    return Z
