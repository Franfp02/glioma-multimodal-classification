"""Confundimiento entre la clase molecular y las variables técnicas (centro de secuenciación, TSS, ...).

Para cada variable se construye la tabla de contingencia ``variable x Clase_Molecular`` y se calculan:

* Chi-cuadrado de Pearson (con aviso de celdas esperadas < 5, donde no es fiable).
* Test exacto de Fisher r x c (``fisher.test`` de R; si el espacio de la red no basta se usa Monte Carlo con semilla).
* V de Cramér como tamaño del efecto (0 = independencia, 1 = asociación perfecta = colinealidad total).
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from glioma.utils.r_bridge import r_fisher_test

logger = logging.getLogger(__name__)


def contingency_table(meta: pd.DataFrame, variable: str, target: str) -> pd.DataFrame:
    """Tabla de contingencia de conteos (filas = niveles de ``variable``, columnas = niveles de ``target``)."""
    return pd.crosstab(meta[variable].astype(str), meta[target].astype(str))


def association_test(table: pd.DataFrame, n_simulations: int, seed: int) -> dict[str, float | str]:
    """Chi-cuadrado, Fisher y V de Cramér de una tabla de contingencia."""
    observed = table.to_numpy()
    n = observed.sum()
    if min(observed.shape) < 2:      # variable o clase con un único nivel: no hay asociación definible
        return {"n": int(n), "n_levels": observed.shape[0], "chi2": 0.0, "dof": 0, "chi2_p": 1.0, "fisher_p": 1.0,
                "fisher_method": "not_applicable", "cramers_v": float("nan"), "pct_cells_expected_lt5": 0.0}
    chi2, chi_p, dof, expected = chi2_contingency(observed, correction=False)
    fisher_p, method = r_fisher_test(observed, n_simulations, seed)
    min_dim = min(observed.shape) - 1
    return {"n": int(n), "n_levels": observed.shape[0], "chi2": float(chi2), "dof": int(dof), "chi2_p": float(chi_p),
            "fisher_p": fisher_p, "fisher_method": method,
            "cramers_v": float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 and n > 0 else float("nan"),
            "pct_cells_expected_lt5": float((expected < 5).mean() * 100.0)}


def run_confounding(meta: pd.DataFrame, target: str, variables: Sequence[str], n_simulations: int = 100000,
                    seed: int = 42, alpha: float = 0.05) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Asociación ``target`` vs cada variable.

    Returns:
        (tabla de resultados con una fila por variable, diccionario que asigna a cada variable su tabla de contingencia).
    """
    rows, tables = [], {}
    for variable in variables:
        table = contingency_table(meta, variable, target)
        tables[variable] = table
        result = {"variable": variable, "target": target, **association_test(table, n_simulations, seed)}
        result["significant"] = bool(min(result["chi2_p"], result["fisher_p"]) < alpha)
        rows.append(result)
        logger.info("Confundimiento %s vs %s: chi2=%.1f (p=%.2e) | Fisher p=%.2e [%s] | V de Cramér=%.3f | celdas esp.<5: %.0f%%",
                    target, variable, result["chi2"], result["chi2_p"], result["fisher_p"], result["fisher_method"],
                    result["cramers_v"], result["pct_cells_expected_lt5"])
    return pd.DataFrame(rows), tables
