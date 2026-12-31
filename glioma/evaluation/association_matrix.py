"""Matriz de asociación categórica entre factores técnicos y la variable objetivo (colinealidad exacta).

Para cada par de variables se calculan sobre la tabla de contingencia:

* **V de Cramér** (cruda y con corrección de sesgo de Bergsma-Wicher; la cruda se infla con muchos niveles, p. ej. TSS).
* **Información Mutua Normalizada (NMI)**, normalizada con la media geométrica ``I / sqrt(H(x) H(y))``.
* **U de Theil dirigida** ``U(x|y) = I(x;y) / H(x)``: fracción de la incertidumbre de ``x`` que ``y`` elimina. ``U(x|y) = 1``
  significa que ``y`` determina por completo a ``x`` (cada nivel de ``y`` fija un único nivel de ``x``): ``x`` no aporta información propia y
  su efecto aleatorio no es identificable por separado de ``y``.
* p-valores de Chi-cuadrado y de Fisher (exacto si la tabla es pequeña; Monte Carlo con semilla en caso contrario).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from glioma.utils.r_bridge import r_fisher_test

logger = logging.getLogger(__name__)
METRICS = ("cramers_v_bc", "cramers_v", "nmi", "chi2_p", "fisher_p")


def _entropy(probabilities: np.ndarray) -> float:
    """Entropía de Shannon (nats) de un vector de probabilidades."""
    p = probabilities[probabilities > 0]
    return float(-(p * np.log(p)).sum())


def information_measures(table: np.ndarray) -> dict[str, float]:
    """Información mutua, NMI y U de Theil (ambas direcciones) de una tabla de contingencia."""
    joint = table / table.sum()
    h_row, h_col = _entropy(joint.sum(axis=1)), _entropy(joint.sum(axis=0))
    mutual = max(h_row + h_col - _entropy(joint.ravel()), 0.0)
    return {"mutual_info": mutual, "nmi": mutual / np.sqrt(h_row * h_col) if h_row > 0 and h_col > 0 else float("nan"),
            "theil_row_given_col": mutual / h_row if h_row > 0 else float("nan"),
            "theil_col_given_row": mutual / h_col if h_col > 0 else float("nan")}


def cramers_v(chi2: float, n: int, rows: int, cols: int) -> tuple[float, float]:
    """V de Cramér cruda y corregida por sesgo (Bergsma-Wicher, 2013)."""
    raw = float(np.sqrt(chi2 / (n * (min(rows, cols) - 1))))
    phi2 = max(0.0, chi2 / n - (rows - 1) * (cols - 1) / (n - 1))
    r_c, c_c = rows - (rows - 1) ** 2 / (n - 1), cols - (cols - 1) ** 2 / (n - 1)
    return raw, float(np.sqrt(phi2 / max(min(r_c, c_c) - 1, 1e-12)))


def pair_association(x: pd.Series, y: pd.Series, n_simulations: int, seed: int, max_exact_cells: int) -> dict[str, float | str]:
    """Todas las métricas de asociación entre dos variables categóricas (filas = ``x``, columnas = ``y``)."""
    table = pd.crosstab(x.astype(str), y.astype(str)).to_numpy()
    n, (rows, cols) = int(table.sum()), table.shape
    if min(rows, cols) < 2:
        return {"n": n, "levels_x": rows, "levels_y": cols, "cramers_v": 0.0, "cramers_v_bc": 0.0, "nmi": 0.0, "chi2": 0.0,
                "chi2_p": 1.0, "fisher_p": 1.0, "fisher_method": "not_applicable", "theil_x_given_y": 0.0, "theil_y_given_x": 0.0,
                "pct_cells_expected_lt5": 0.0}
    chi2, chi_p, _, expected = chi2_contingency(table, correction=False)
    v_raw, v_bc = cramers_v(chi2, n, rows, cols)
    info = information_measures(table)
    fisher_p, method = r_fisher_test(table, n_simulations, seed, max_exact_cells)
    return {"n": n, "levels_x": rows, "levels_y": cols, "cramers_v": v_raw, "cramers_v_bc": v_bc, "nmi": info["nmi"],
            "chi2": float(chi2), "chi2_p": float(chi_p), "fisher_p": fisher_p, "fisher_method": method,
            "theil_x_given_y": info["theil_row_given_col"], "theil_y_given_x": info["theil_col_given_row"],
            "pct_cells_expected_lt5": float((expected < 5).mean() * 100.0)}


def association_matrices(meta: pd.DataFrame, variables: Sequence[str], n_simulations: int = 20000, seed: int = 42,
                         max_exact_cells: int = 30) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Matrices cuadradas de asociación entre ``variables`` y tabla larga con todas las métricas por par.

    Returns:
        (diccionario que asigna una matriz a cada medida de ``{"cramers_v_bc", "cramers_v", "nmi", "chi2_p", "fisher_p", "theil_u"}``; ``theil_u[i, j]`` = ``U(i|j)``,
        tabla larga con una fila por par no ordenado).
    """
    names = list(variables)
    mats = {m: pd.DataFrame(np.eye(len(names)) if m in ("cramers_v_bc", "cramers_v", "nmi", "theil_u") else np.zeros((len(names),) * 2),
                            index=names, columns=names) for m in (*METRICS, "theil_u")}
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = pair_association(meta[a], meta[b], n_simulations, seed, max_exact_cells)
            rows.append({"variable_a": a, "variable_b": b, **res})
            for metric in METRICS:
                mats[metric].loc[a, b] = mats[metric].loc[b, a] = res[metric]
            mats["theil_u"].loc[a, b], mats["theil_u"].loc[b, a] = res["theil_x_given_y"], res["theil_y_given_x"]
            logger.info("Asociación %s ~ %s: V_bc=%.3f (cruda %.3f) | NMI=%.3f | U(%s|%s)=%.2f, U(%s|%s)=%.2f | Fisher p=%.1e [%s]",
                        a, b, res["cramers_v_bc"], res["cramers_v"], res["nmi"], a, b, res["theil_x_given_y"], b, a,
                        res["theil_y_given_x"], res["fisher_p"], res["fisher_method"])
    return mats, pd.DataFrame(rows)
