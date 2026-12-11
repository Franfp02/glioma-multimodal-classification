"""Tablas CSV y LaTeX del conjunto de prueba independiente: rendimiento ``Puntual [IC95 inferior - IC95 superior]`` y contrastes pareados sobre el AUROC.

El CSV contiene el texto de cada celda tal como se publica; el LaTeX (``booktabs``, ``\\resizebox`` al ancho de página) reutiliza esas mismas
cadenas con los caracteres especiales escapados (``%`` como ``\\%``, ``IC 95\\,\\%``), el menos como ``$-$`` y el guion de intervalo como ``--``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

from glioma.evaluation.table_render import tex_escape
from glioma.utils.atomic_io import write_csv_atomic

MAIN_COLUMNS: dict[str, str] = {"Macro OvR AUROC": "auroc", "Macro OvR AUCPRC": "auprc", "MCC": "mcc", "Macro F1": "f1_macro"}
SUPPLEMENTARY_COLUMNS: dict[str, str] = {"Macro F1": "f1_macro", "Balanced Accuracy": "balanced_accuracy", "Accuracy": "accuracy",
                                         "Precision": "precision_macro", "Recall": "recall_macro"}
HYPOTHESIS_COLUMNS: tuple[str, ...] = ("Comparación", "ΔAUROC (IC 95 %)", "Valor p original", "Valor p ajustado (BH FDR)")
_TEX_HEADERS = {"ΔAUROC (IC 95 %)": r"$\Delta$AUROC (IC 95\,\%)", "Valor p original": "Valor $p$ original",
                "Valor p ajustado (BH FDR)": "Valor $p$ ajustado (BH FDR)"}
_MINUS = "\u00a7M\u00a7"


def format_interval(point: float, low: float, high: float, signed: bool = False) -> str:
    """``0.982 [0.965 - 0.994]`` (con signo explícito en las diferencias si ``signed``)."""
    sign = "+" if signed else ""
    return f"{point:{sign}.3f} [{low:{sign}.3f} - {high:{sign}.3f}]"


def performance_table(keys: Sequence[str], labels: Mapping[str, str], point: Mapping[str, Mapping[str, float]],
                      interval: Mapping[str, Mapping[str, tuple[float, float]]], columns: Mapping[str, str]) -> pd.DataFrame:
    """Una fila por modelo y una columna por métrica con ``Puntual [IC95]``."""
    rows = [{"Modelo": labels[k], **{col: format_interval(point[k][m], *interval[k][m]) for col, m in columns.items()}} for k in keys]
    return pd.DataFrame(rows)


def long_metrics_table(keys: Sequence[str], labels: Mapping[str, str], point: Mapping[str, Mapping[str, float]],
                       interval: Mapping[str, Mapping[str, tuple[float, float]]], metrics: Sequence[str], n_boot: int) -> pd.DataFrame:
    """Formato largo numérico (modelo, métrica, estimación puntual y límites del IC 95 %) con todas las métricas."""
    rows = [{"model": labels[k], "metric": m, "point": point[k][m], "ci95_low": interval[k][m][0], "ci95_high": interval[k][m][1],
             "n_bootstrap": n_boot} for k in keys for m in metrics]
    return pd.DataFrame(rows)


def hypothesis_table(rows: Sequence[Mapping[str, float | str]]) -> pd.DataFrame:
    """Tabla de contrastes: celdas de texto publicables y, al final, las columnas numéricas (``delta``, ``ci_low``, ``ci_high``, ``p_*``)."""
    shown = [{"Comparación": r["label"], "ΔAUROC (IC 95 %)": format_interval(r["delta"], r["ci_low"], r["ci_high"], signed=True),
              "Valor p original": f"{r['p_value']:.4f}", "Valor p ajustado (BH FDR)": f"{r['p_adjusted']:.4f}",
              "delta": r["delta"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_value": r["p_value"],
              "p_adjusted": r["p_adjusted"]} for r in rows]
    return pd.DataFrame(shown)


def _tex_cell(text: str) -> str:
    """Escapa una celda: menos tipográfico, guion de intervalo como ``--`` y caracteres especiales."""
    marked = re.sub(r"(?<![\d.])-(?=\d)", _MINUS, str(text)).replace(" - ", " \u2013 ")
    return tex_escape(marked).replace(_MINUS, "$-$")


def to_latex(table: pd.DataFrame, caption: str, label: str, note: Optional[str] = None) -> str:
    """Tabla LaTeX ``booktabs`` de las columnas visibles de ``table`` (las numéricas auxiliares no se incluyen)."""
    shown = [c for c in table.columns if c in _TEX_HEADERS or c in ("Modelo", "Comparación") or c in MAIN_COLUMNS or c in SUPPLEMENTARY_COLUMNS]
    head = " & ".join(_TEX_HEADERS.get(c, tex_escape(c)) for c in shown)
    body = [" & ".join(_tex_cell(v) for v in row) + r" \\" for row in table[shown].itertuples(index=False)]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\resizebox{\textwidth}{!}{%", rf"\begin{{tabular}}{{l{'c' * (len(shown) - 1)}}}", r"\toprule", head + r" \\", r"\midrule",
             *body, r"\bottomrule", r"\end{tabular}}"]
    if note:
        lines += [r"\par\vspace{2pt}\begin{minipage}{\textwidth}\footnotesize", note, r"\end{minipage}"]
    return "\n".join([*lines, r"\end{table}", ""])


def write_table(table: pd.DataFrame, base: Path, caption: str, label: str, note: Optional[str] = None) -> list[Path]:
    """Escribe ``<base>.csv`` y ``<base>.tex``; devuelve ambas rutas."""
    base = Path(base)
    csv_path = write_csv_atomic(table, base.with_suffix(".csv"))
    tex_path = base.with_suffix(".tex")
    tex_path.write_text(to_latex(table, caption, label, note), encoding="utf-8")
    return [csv_path, tex_path]
