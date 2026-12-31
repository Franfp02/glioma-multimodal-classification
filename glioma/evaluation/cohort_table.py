"""Tabla 1: caracterización clínica y molecular de la cohorte multimodal final por ``Clase_Molecular``.

Cada p-valor es un contraste omnibus de la asociación de la variable con la clase, por casos disponibles:

* Variables continuas, Kruskal-Wallis.
* Variables categóricas, chi-cuadrado de Pearson si se cumple la regla de Cochran (>= 80 % de esperadas >= 5 y
  ninguna < 1); si no, Fisher exacto (2x2) o Fisher-Freeman-Halton por Monte Carlo (r x c, semilla
  ``master_seed``).
* ``idh_status`` y ``codeletion_1p19q`` no se contrastan: definen la clase (circularidad).

Las notas al pie se generan solo para los contrastes que se ejecutaron realmente.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from glioma.evaluation.table_render import (LABEL_COL, NOT_APPLICABLE, P_COL, executed_tests,  # noqa: F401
                                            export_table1, to_latex, to_markdown)
from glioma.utils.config import load_config

logger = logging.getLogger(__name__)
_CFG = load_config("global")
TARGET_COLUMN: str = _CFG["project"]["target_variable"]
MASTER_SEED: int = _CFG["reproducibility"]["master_seed"]
N_PERMUTATIONS: int = 100_000
DAYS_PER_MONTH: float = 30.4375
MISSING_LABEL: str = "No disponible"
TABLE_CLASS_ORDER: list[str] = ["IDH_WT", "IDH_Mut_Noncodel", "IDH_Mut_Codel"]
CLASSES: list[str] = [*[c for c in TABLE_CLASS_ORDER if c in _CFG["project"]["classes"]],
                      *[c for c in _CFG["project"]["classes"] if c not in TABLE_CLASS_ORDER]]
_PERMS = f"{N_PERMUTATIONS:,}".replace(",", ".")
TEST_NOTES_TEX = {
    "Kruskal-Wallis": r"Prueba de Kruskal-Wallis para variables continuas no paramétricas (resumidas como mediana [rango intercuartílico]).",
    "Chi-cuadrado": r"Prueba de $\chi^2$ de Pearson (frecuencias esperadas adecuadas según la regla de Cochran: "
                    r"$\ge 80\%$ de esperadas $\ge 5$ y ninguna $< 1$).",
    "Fisher exacto": r"Prueba exacta de Fisher (tabla $2 \times 2$ con frecuencias esperadas $< 5$).",
    "Fisher-Freeman-Halton (Monte Carlo)": rf"Prueba exacta de Fisher-Freeman-Halton aproximada mediante simulación de Monte Carlo "
                                           rf"({_PERMS} permutaciones; tabla $r \times c$ con frecuencias esperadas bajas).",
}
TEST_NOTES_MD = {
    "Kruskal-Wallis": TEST_NOTES_TEX["Kruskal-Wallis"],
    "Chi-cuadrado": "Prueba de χ² de Pearson (frecuencias esperadas adecuadas según la regla de Cochran: ≥ 80 % de esperadas ≥ 5 y ninguna < 1).",
    "Fisher exacto": "Prueba exacta de Fisher (tabla 2 × 2 con frecuencias esperadas < 5).",
    "Fisher-Freeman-Halton (Monte Carlo)": "Prueba exacta de Fisher-Freeman-Halton aproximada mediante simulación de Monte Carlo "
                                           f"({_PERMS} permutaciones; tabla r × c con frecuencias esperadas bajas).",
}
GENERAL_NOTE: str = (
    "Los porcentajes se calculan sobre los casos con información disponible en cada columna. El estado de IDH y la "
    "co-delección 1p/19q no se someten a contraste estadístico por ser los marcadores definitorios de las subclases de "
    "la variable objetivo (evitando circularidad). Datos histológicos y moleculares proceden de Ceccarelli et al. "
    "(Cell 2016). El tiempo de seguimiento representa el tiempo de observación registrado (hasta el fallecimiento o "
    "último contacto).")
_LEVELS = {
    "gender": {"male": "Masculino", "female": "Femenino"},
    "vital_status": {"Alive": "Vivo", "Dead": "Fallecido"},
    "histologia_antigua": {"astrocytoma": "Astrocitoma", "oligoastrocytoma": "Oligoastrocitoma",
                           "oligodendroglioma": "Oligodendroglioma", "glioblastoma": "Glioblastoma"},
    "grado_antiguo": {"G2": "Grado 2", "G3": "Grado 3", "G4": "Grado 4"},
    "tert_status": {"WT": "Wild-type", "Mutant": "Mutado"},
    "atrx_status": {"WT": "Wild-type", "Mutant": "Mutado"},
    "mgmt_status": {"Unmethylated": "No metilado", "Methylated": "Metilado"},
    "chr7_10_status": {"No combined CNA": "Sin alteración combinada", "Gain chr 7 & loss chr 10": "Ganancia de chr 7 y pérdida de chr 10"},
}
# (sección, [(columna, tipo, etiqueta)]). Continuas: sin "mediana [RIQ]" en la etiqueta (lo define la nota 'a').
_SPEC = [
    ("Datos demográficos y de cohorte", [("age_at_diagnosis", "num", "Edad al diagnóstico (años)"),
                                         ("gender", "cat", "Sexo, n (%)"),
                                         ("cohort_project", "cat", "Proyecto TCGA de origen, n (%)")]),
    ("Histología y grado (clasificación original TCGA, previa a OMS 2021)",
     [("histologia_antigua", "cat", "Histología primaria, n (%)"),
      ("grado_antiguo", "cat", "Grado tumoral OMS (clasificación original), n (%)")]),
    ("Perfil molecular", [("tert_status", "cat", "Mutación del promotor de TERT, n (%)"),
                          ("atrx_status", "cat", "Mutación de ATRX, n (%)"),
                          ("mgmt_status", "cat", "Metilación del promotor de MGMT, n (%)"),
                          ("chr7_10_status", "cat", "Alteración cromosómica combinada (chr 7 / chr 10), n (%)"),
                          ("cna_cdkn2a", "cat", "Alteración del número de copias de CDKN2A, n (%)"),
                          ("cna_cdkn2b", "cat", "Alteración del número de copias de CDKN2B, n (%)"),
                          ("cna_egfr", "cat", "Alteración del número de copias de EGFR, n (%)")]),
    ("Evolución clínica", [("vital_status", "cat", "Estado vital, n (%)"),
                           ("followup_months", "num", "Tiempo de seguimiento observado (meses)")]),
]


def format_p(p: Optional[float]) -> str:
    """Formato de publicación: ``p < 0.001``, ``p = 0.042``; guion largo si no hay contraste."""
    if p is None or np.isnan(p):
        return "—"
    if p < 0.001:
        return "p < 0.001"
    return "p > 0.999" if round(p, 3) >= 1 else f"p = {p:.3f}"


def _monte_carlo_chi2_p(codes_a: np.ndarray, codes_b: np.ndarray, expected: np.ndarray, observed_stat: float) -> float:
    """p de permutación del estadístico chi-cuadrado con márgenes fijos (Fisher-Freeman-Halton)."""
    rng, shape = np.random.default_rng(MASTER_SEED), expected.shape
    hits = 0
    for _ in range(N_PERMUTATIONS):
        table = np.bincount(codes_a * shape[1] + rng.permutation(codes_b), minlength=shape[0] * shape[1]).reshape(shape)
        hits += ((table - expected) ** 2 / expected).sum() >= observed_stat - 1e-9
    return (1 + hits) / (N_PERMUTATIONS + 1)


def categorical_test(values: pd.Series, groups: pd.Series) -> tuple[Optional[float], str]:
    """Contraste de asociación categórica; devuelve ``(p, nombre_del_test)`` o ``(None, NOT_APPLICABLE)``."""
    pair = pd.DataFrame({"v": values, "g": groups}).dropna()
    table = pd.crosstab(pair["v"], pair["g"])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None, NOT_APPLICABLE
    chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
    if (expected >= 5).mean() >= 0.8 and expected.min() >= 1:
        return float(p), "Chi-cuadrado"
    if table.shape == (2, 2):
        return float(stats.fisher_exact(table)[1]), "Fisher exacto"
    # Códigos reconstruidos desde la tabla de contingencia: el resultado no depende del orden de las filas
    rows, cols = np.indices(table.shape)
    counts = table.to_numpy().ravel()
    codes_a, codes_b = np.repeat(rows.ravel(), counts), np.repeat(cols.ravel(), counts)
    return _monte_carlo_chi2_p(codes_a, codes_b, expected, chi2), "Fisher-Freeman-Halton (Monte Carlo)"


def numeric_test(values: pd.Series, groups: pd.Series) -> tuple[Optional[float], str]:
    """Kruskal-Wallis entre clases; ``(None, NOT_APPLICABLE)`` si no hay >= 2 grupos o todos los valores son iguales."""
    samples = [g.dropna().to_numpy() for _, g in values.groupby(groups) if g.notna().any()]
    if len(samples) < 2 or np.unique(np.concatenate(samples)).size < 2:
        return None, NOT_APPLICABLE
    return float(stats.kruskal(*samples).pvalue), "Kruskal-Wallis"


def _observed_followup_months(df: pd.DataFrame) -> pd.Series:
    """Tiempo observado: ``days_to_death`` si fallecido (si existe), si no ``days_to_last_follow_up``."""
    dead = df["vital_status"].eq("Dead") & df["days_to_death"].notna()
    return (df["days_to_death"].where(dead, df["days_to_last_follow_up"])
            .fillna(df[["days_to_death", "days_to_last_follow_up"]].max(axis=1)) / DAYS_PER_MONTH)


def fmt_n(n: int, total: int) -> str:
    """``n (%)`` con un decimal; guion largo si el denominador es 0."""
    return f"{n} ({100 * n / total:.1f})" if total else "—"


def fmt_num(x: float, decimals: int = 1, thousands: bool = False) -> str:
    """Número con ``decimals`` decimales; con ``thousands`` separa los miles con el espacio fino ``\\,`` de LaTeX."""
    text = f"{x:,.{decimals}f}"
    return text.replace(",", r"\,") if thousands else text.replace(",", "")


def fmt_median(values: pd.Series, decimals: int = 1, thousands: bool = False) -> str:
    """``mediana [Q1–Q3]`` (rango intercuartílico); guion largo si no hay valores."""
    v = values.dropna()
    if v.empty:
        return "—"
    q = [fmt_num(x, decimals, thousands) for x in (v.median(), v.quantile(.25), v.quantile(.75))]
    return f"{q[0]} [{q[1]}–{q[2]}]"


def column_masks(df: pd.DataFrame, total_name: str) -> dict[str, pd.Series]:
    """Máscaras de las columnas de datos: total ``<total_name> (N = ..)`` y una por clase presente (``<clase> (n = ..)``)."""
    masks = {f"{total_name} (N = {len(df)})": pd.Series(True, index=df.index)}
    masks.update({f"{c} (n = {(df[TARGET_COLUMN] == c).sum()})": df[TARGET_COLUMN] == c
                  for c in CLASSES if (df[TARGET_COLUMN] == c).any()})
    return masks


def table_row(columns: list[str], label: str, **cells: str) -> dict[str, str]:
    """Fila vacía de la tabla con la etiqueta y las celdas indicadas."""
    return {**{c: "" for c in columns}, LABEL_COL: label, **cells}


def variable_rows(df: pd.DataFrame, col: str, kind: str, label: str, groups: pd.Series, columns: list[str],
                  masks: dict[str, pd.Series], *, labels: Optional[dict[str, str]] = None, run_test: bool = True,
                  test_values: Optional[pd.Series] = None, decimals: int = 1,
                  thousands: bool = False) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Filas de una variable (cabecera con p, niveles y ``No disponible``) y su ``layout``.

    Args:
        labels: Etiquetas de nivel en el orden de presentación (por defecto ``_LEVELS[col]``).
        run_test: Si es ``False`` no se contrasta (tabla sin columna ``p-valor``; no se emite nota del contraste).
        test_values: Serie sobre la que se contrasta si difiere de la mostrada (p. ej. sin agrupar niveles raros).
        decimals, thousands: Formato de las medianas ``[RIC]`` de variables continuas.
    """
    series = df[col]
    p, test = ((numeric_test if kind == "num" else categorical_test)(series if test_values is None else test_values,
                                                                      groups) if run_test else (None, ""))
    rows = [table_row(columns, label, **({P_COL: format_p(p)} if run_test else {}))]
    layout = [{"kind": "variable", "test": test}]
    if kind == "num":
        rows[0].update({c: fmt_median(series[m], decimals, thousands) for c, m in masks.items()})
    else:
        labels = _LEVELS.get(col, {}) if labels is None else labels
        levels = [lv for lv in labels if lv in set(series.dropna())] + sorted(set(series.dropna()) - set(labels))
        for lv in levels:  # % sobre casos disponibles de cada columna
            rows.append(table_row(columns, "  " + labels.get(lv, str(lv)), **{
                c: fmt_n(int((series[m] == lv).sum()), int(series[m].notna().sum())) for c, m in masks.items()}))
            layout.append({"kind": "level", "test": ""})
    if series.isna().any():  # recuento absoluto y % sobre el total de la columna
        rows.append(table_row(columns, "  " + MISSING_LABEL, **{c: fmt_n(int(series[m].isna().sum()), int(m.sum()))
                                                                for c, m in masks.items()}))
        layout.append({"kind": "level", "test": ""})
    return rows, layout


def generate_clinical_table1(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Construye la Tabla 1 (por ``Clase_Molecular``) y su código LaTeX.

    Args:
        df: Cohorte multimodal final (``patient_splits.csv``), un paciente por fila.

    Returns:
        ``(tabla, latex)``. ``tabla`` tiene las columnas ``Característica``, ``Cohorte Total (N = ..)``, una por
        clase (``IDH_WT``, ``IDH_Mut_Noncodel``, ``IDH_Mut_Codel``) y ``p-valor``. ``tabla.attrs`` guarda
        ``layout`` y ``caption_md`` para el exportador Markdown (:func:`table1_to_markdown`).

    Raises:
        ValueError: Si faltan ``patient_id`` o ``Clase_Molecular``, o hay pacientes duplicados / sin clase.
    """
    if not {"patient_id", TARGET_COLUMN} <= set(df.columns) or df["patient_id"].duplicated().any():
        raise ValueError("Se requiere un paciente por fila con 'patient_id' y 'Clase_Molecular'")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("La Tabla 1 solo admite pacientes con Clase_Molecular válida")
    has_followup = {"vital_status", "days_to_death", "days_to_last_follow_up"} <= set(df.columns)
    df = df.assign(followup_months=_observed_followup_months(df)) if has_followup else df.copy()
    n_total = len(df)
    masks = column_masks(df, "Cohorte Total")
    columns = [LABEL_COL, *masks, P_COL]

    rows: list[dict[str, str]] = []
    layout: list[dict[str, str]] = []
    for section, variables in _SPEC:
        block_rows: list[dict[str, str]] = []
        block_layout: list[dict[str, str]] = []
        for col, kind, label in variables:
            if col not in df or df[col].isna().all():
                logger.info("Tabla 1: variable '%s' sin datos en la cohorte; se omite", col)
                continue
            var_rows, var_layout = variable_rows(df, col, kind, label, df[TARGET_COLUMN], columns, masks)
            block_rows, block_layout = block_rows + var_rows, block_layout + var_layout
        if block_rows:
            rows += [table_row(columns, section), *block_rows]
            layout += [{"kind": "section", "test": ""}, *block_layout]

    table = pd.DataFrame(rows, columns=columns).fillna("")
    caption_tex = (f"Caracterización clínica y molecular de la cohorte multimodal final de gliomas "
                   f"(TCGA-LGG y TCGA-GBM, $N = {n_total}$) según grupo molecular.")
    table.attrs.update(layout=layout, caption_md=caption_tex.replace(f"$N = {n_total}$", f"*N* = {n_total}"))
    return table, to_latex(table, caption_tex, "tab:table1_clinical", TEST_NOTES_TEX, GENERAL_NOTE)


def table1_to_markdown(table: pd.DataFrame) -> str:
    """Versión Markdown de la Tabla 1 (usa los metadatos de ``table.attrs``)."""
    notes = {t: TEST_NOTES_MD[t] for t in executed_tests(table)}
    return to_markdown(table, table.attrs["caption_md"], notes, GENERAL_NOTE)
