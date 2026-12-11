"""Estabilidad de Nogueira de las firmas de Stabl, contraste entre variantes, tablas y figura.

El análisis parte de las firmas ya cargadas por :mod:`glioma.evaluation.tournament_report` y del tamaño del universo génico
de cada partición (``n_genes_kept`` y ``n_genes_input`` de ``fold_info``). No lee el conjunto de prueba independiente ni modifica los *checkpoints*.
Los contrastes se informan mediante el estadístico y el valor p, sin designar ninguna variante como preferida.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from glioma.evaluation.figure_io import save_figure  # noqa: E402
from glioma.evaluation.nogueira_stability import (Z_CRITICAL_95, build_selection_matrix,  # noqa: E402
                                                   compare_nogueira_stabilities, compute_nogueira_stability)
from glioma.models.stabl_variants import VARIANTS  # noqa: E402
from glioma.utils.atomic_io import write_csv_atomic  # noqa: E402

logger = logging.getLogger(__name__)

DISPLAY: dict[str, str] = {"lasso": "Stabl Lasso", "adaptive_lasso": "Stabl Adaptive Lasso"}


def universe_options(kept: Sequence[int], n_input: Sequence[int]) -> dict[str, int]:
    """Valores de ``d`` evaluados, a saber el mínimo, la mediana y el máximo de genes tras ``filterByExpr`` y la matriz de entrada."""
    return {"min_kept": int(min(kept)), "median_kept": int(round(float(np.median(kept)))), "max_kept": int(max(kept)),
            "input_matrix": int(max(n_input))}


def variant_table(signatures: Mapping[str, Sequence[set]], d: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Tabla por variante con la estabilidad, su varianza, su IC95 % y descriptivos del tamaño de las firmas, junto con las matrices ``Z``."""
    rows, matrices = [], {}
    for variant in VARIANTS:
        z = build_selection_matrix(signatures[variant], d)
        phi, var = compute_nogueira_stability(z)
        sizes = z.sum(axis=1)
        rows.append({"variant": DISPLAY[variant], "n_partitions": z.shape[0], "d": d, "k_bar": sizes.mean(), "k_min": sizes.min(),
                     "k_max": sizes.max(), "n_empty_signatures": int((sizes == 0).sum()),
                     "n_distinct_genes": int((z.sum(axis=0) > 0).sum()), "phi": phi, "variance": var, "se": var**0.5,
                     "ci95_low": phi - Z_CRITICAL_95 * var**0.5, "ci95_high": phi + Z_CRITICAL_95 * var**0.5})
        matrices[variant] = z
    return pd.DataFrame(rows), matrices


def sensitivity_table(signatures: Mapping[str, Sequence[set]], options: Mapping[str, int], alpha: float) -> pd.DataFrame:
    """Contraste del Teorema 9 y de su extensión pareada para cada valor candidato del universo ``d``."""
    keys = ("phi_1", "phi_2", "delta_phi", "t_statistic", "p_value", "reject_h0", "t_paired", "p_paired", "reject_h0_paired")
    rows = []
    for name, d in options.items():
        z1, z2 = (build_selection_matrix(signatures[v], d) for v in VARIANTS)
        result = compare_nogueira_stabilities(z1, z2, alpha)
        rows.append({"d_choice": name, "d": d, **{k: result[k] for k in keys}})
    return pd.DataFrame(rows)


def stability_figure(table: pd.DataFrame, comparison: Mapping[str, Any], base: Path) -> list[Path]:
    """Barras de la estabilidad con su IC95 % para las dos variantes, con el resultado del contraste en el título."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.bar(table["variant"], table["phi"], yerr=Z_CRITICAL_95 * table["se"], color=sns.color_palette("colorblind", 2), capsize=6,
           edgecolor="black", linewidth=0.8)
    ax.set_ylabel(r"Estabilidad de Nogueira $\hat{\Phi}$ (IC 95 %)")
    ax.set_ylim(0, max(1.0, float((table["phi"] + 2 * table["se"]).max())))
    ax.set_title(f"$T_M$ = {comparison['t_statistic']:.2f}, p = {comparison['p_value']:.3g} (M = {int(table['n_partitions'].iloc[0])})")
    ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    return save_figure(fig, base)


def analyze_stability(signatures: Mapping[str, Sequence[set]], kept: Sequence[int], n_input: Sequence[int], alpha: float,
                      d: Optional[int] = None) -> dict[str, Any]:
    """Calcula la estabilidad de cada variante, el contraste entre ambas y su sensibilidad al universo ``d``.

    Args:
        signatures: Conjuntos de genes por partición para cada variante de Stabl.
        kept: Genes retenidos por ``filterByExpr`` en cada partición.
        n_input: Genes de entrada de cada partición.
        alpha: Nivel de significación bilateral del Teorema 9.
        d: Universo común. Por defecto se emplea la mediana de genes retenidos.

    Returns:
        Diccionario con las tablas ``stability``, ``comparison`` y ``sensitivity``, el universo principal ``d_main``, las
        opciones de ``d`` y el contraste completo ``test``.

    Raises:
        ValueError: Si la estabilidad no está definida (firmas siempre vacías o con todo el universo).
    """
    options = universe_options(kept, n_input)
    d_main = int(d) if d is not None else options["median_kept"]
    table, matrices = variant_table(signatures, d_main)
    test = compare_nogueira_stabilities(matrices["lasso"], matrices["adaptive_lasso"], alpha)
    flat = {k: v for k, v in test.items() if not k.startswith("ci95")}
    comparison = pd.DataFrame([{"variant_1": DISPLAY["lasso"], "variant_2": DISPLAY["adaptive_lasso"], "d": d_main, **flat}])
    return {"stability": table, "comparison": comparison, "sensitivity": sensitivity_table(signatures, options, alpha),
            "d_main": d_main, "d_options": options, "test": test}


def write_stability_outputs(result: Mapping[str, Any], tables_dir: Path, plots_dir: Path, prefix: str) -> tuple[list[Path], list[Path]]:
    """Guarda las tres tablas y la figura con el prefijo ``<prefix>_nogueira``.

    Returns:
        Rutas de las tablas y de las figuras escritas.
    """
    stem = f"{prefix}_nogueira"
    tables = []
    for key, name in (("stability", "stability"), ("comparison", "comparison"), ("sensitivity", "d_sensitivity")):
        path = tables_dir / f"{stem}_{name}.csv"
        write_csv_atomic(result[key], path)
        tables.append(path)
    figures = stability_figure(result["stability"], result["test"], plots_dir / f"{stem}_stability")
    logger.info("Nogueira con d = %d: Phi %s = %.4f, Phi %s = %.4f, T_M = %.3f, p = %.4g", result["d_main"], DISPLAY["lasso"],
                result["test"]["phi_1"], DISPLAY["adaptive_lasso"], result["test"]["phi_2"], result["test"]["t_statistic"],
                result["test"]["p_value"])
    return tables, figures
