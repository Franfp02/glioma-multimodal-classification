"""Tabla estadística de la firma transcriptómica definitiva (CSV y versión ``.tex``).

Las columnas salen del entrenamiento: frecuencia de selección de Stabl, coeficientes de la regresión logística, contraste multiclase con
corrección de Benjamini-Hochberg y recurrencia de cada gen en las particiones del torneo.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

import pandas as pd

from glioma.evaluation.plot_labels import DEFAULT_LEVEL_LABELS
from glioma.evaluation.table_render import tex_escape

logger = logging.getLogger(__name__)

COL_SYMBOL, COL_ENSEMBL = "Símbolo HGNC", "ID Ensembl"
COL_STABL, COL_NLOG = "Frecuencia Stabl (f_i)", "-log10(p_adj)"
CLASS_LABELS = DEFAULT_LEVEL_LABELS["Clase_Molecular"]
TEX_WIDTHS = {"symbol": 0.16, "freq": 0.10, "beta": 0.10, "nlog": 0.12}


def biological_table(signature: pd.DataFrame, classes: Sequence[str], neglog10_p: Mapping[str, float], recurrence: pd.DataFrame,
                     n_partitions: int) -> pd.DataFrame:
    """Tabla integrada de la firma (una fila por gen, en el orden de ``signature``).

    Args:
        signature: Salida de ``signature_table`` (``gene_id``, ``gene_symbol``, ``stability_max_frequency``, ``coef_<clase>``).
        classes: Clases en el orden de las columnas ``coef_<clase>``.
        neglog10_p: ``-log10(p_adj)`` del contraste multiclase elegido, indexado por ``gene_id``.
        recurrence: Salida de ``recurrence_of`` indexada por ``gene_id`` (columna ``frequency``).
        n_partitions: Particiones del torneo (para la cabecera de la columna de recurrencia).
    """
    table = pd.DataFrame({COL_SYMBOL: signature["gene_symbol"].to_numpy(), COL_ENSEMBL: signature["gene_id"].to_numpy(),
                          COL_STABL: signature["stability_max_frequency"].to_numpy(),
                          f"Frecuencia Torneo ({n_partitions} particiones)": recurrence.loc[signature["gene_id"], "frequency"].to_numpy()})
    for name in classes:
        table[f"Coeficiente LR β ({name})"] = signature[f"coef_{name}"].to_numpy()
    table[COL_NLOG] = [float(neglog10_p[g]) for g in signature["gene_id"]]
    return table


def _cell(value: Any, fmt: str = "{:.2f}") -> str:
    """Celda de la tabla ``.tex``: números con ``fmt`` y texto escapado."""
    if isinstance(value, float):
        return fmt.format(value).replace("-", "$-$")
    return tex_escape(value)


def render_tex(table: pd.DataFrame, classes: Sequence[str], test_label: str, n_partitions: int, label: str = "tab:final_rnaseq_biological") -> str:
    """Versión ``.tex`` de la tabla de la firma (tabla multipágina)."""
    w, k = TEX_WIDTHS, len(classes)
    spec = "".join([rf">{{\RaggedRight\itshape}}p{{{w['symbol']}\textwidth}}", rf"p{{{w['freq']}\textwidth}}" * 2,
                    rf"p{{{w['beta']}\textwidth}}" * k, rf"p{{{w['nlog']}\textwidth}}"])
    head = " & ".join([r"\textbf{Símbolo HGNC}", r"\textbf{$f_i$ Stabl}", rf"\textbf{{$f$ torneo ({n_partitions})}}",
                       *[rf"\textbf{{$\beta$ {tex_escape(CLASS_LABELS.get(c, c))}}}" for c in classes],
                       r"\textbf{$-\log_{10}(p_{\mathrm{adj}})$}"]) + r" \\"
    n_cols = 4 + k
    note = (rf"\multicolumn{{{n_cols}}}{{p{{\textwidth}}}}{{\footnotesize\textit{{Nota.}} $f_i$: frecuencia máxima de selección de Stabl "
            rf"(Adaptive Lasso con \textit{{Model-X Knockoffs}}) en el 100\,\% de la cohorte de desarrollo limpia; $f$ torneo: proporción de las "
            rf"{n_partitions} particiones del torneo en que se seleccionó el gen; $\beta$: coeficientes de la regresión logística "
            rf"multinomial $\ell_2$ en unidades Z-score; $p_{{\mathrm{{adj}}}}$: {tex_escape(test_label)} entre las tres clases con corrección "
            rf"de Benjamini-Hochberg sobre todos los genes (descriptivo: la firma se seleccionó con los mismos pacientes de entrenamiento).}}")
    rows = []
    for _, row in table.iterrows():
        cells = [_cell(row[COL_SYMBOL]), _cell(float(row[COL_STABL])), _cell(float(row[table.columns[3]])),
                 *[_cell(float(row[f"Coeficiente LR β ({c})"])) for c in classes], _cell(float(row[COL_NLOG]), "{:.1f}")]
        rows.append(" & ".join(cells) + r" \\")
    caption = ("Firma transcriptómica definitiva $\\hat{S}_{\\mathrm{final}}$: estabilidad, recurrencia en el torneo y coeficientes del clasificador.")
    return "\n".join([r"% Paquetes: \usepackage{longtable} \usepackage{booktabs} \usepackage{array} \usepackage{ragged2e} \usepackage[utf8]{inputenc}",
                      r"{\footnotesize\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{1.15}",
                      rf"\begin{{longtable}}{{{spec}}}", rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule", head, r"\midrule", r"\endfirsthead",
                      r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot", r"\bottomrule", note + r" \\", r"\endlastfoot",
                      *rows, r"\end{longtable}}", ""])
