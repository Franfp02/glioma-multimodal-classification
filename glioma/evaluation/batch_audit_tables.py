"""Tablas CSV y LaTeX (``booktabs``) de la auditoría de ruido técnico y de la interpretación biológica de la firma."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import pandas as pd

from glioma.evaluation.table_render import tex_escape
from glioma.utils.atomic_io import write_csv_atomic

Fmt = Callable[[Any], str]


def fixed(digits: int = 2) -> Fmt:
    """Formato decimal con menos tipográfico (``$-$``)."""
    return lambda v: "--" if pd.isna(v) else f"{v:.{digits}f}".replace("-", "$-$")


def scientific(v: Any) -> str:
    """Notación científica compacta para valores q (``1.2e-05`` como ``$1.2\\times10^{-5}$``)."""
    if pd.isna(v):
        return "--"
    if v >= 0.01:
        return f"{v:.3f}"
    mantissa, exponent = f"{v:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def pathway_name(term: str) -> str:
    """Nombre de ruta de MSigDB sin prefijo de colección, en minúsculas y recortado a 70 caracteres."""
    body = term.split("_", 1)[1] if "_" in term else term
    return text(body.replace("_", " ").lower()[:70])


def text(v: Any) -> str:
    """Texto escapado para LaTeX."""
    return tex_escape(str(v).replace("_", " "))


def to_latex(frame: pd.DataFrame, columns: Mapping[str, tuple[str, Fmt]], caption: str, label: str, note: Optional[str] = None) -> str:
    """Tabla ``booktabs`` con ``columns = {columna: (cabecera LaTeX, formateador)}``, ajustada al ancho de página."""
    head = " & ".join(header for header, _ in columns.values())
    body = [" & ".join(fmt(row[col]) for col, (_, fmt) in columns.items()) + r" \\" for _, row in frame.iterrows()]
    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\resizebox{\textwidth}{!}{%",
             rf"\begin{{tabular}}{{l{'c' * (len(columns) - 1)}}}", r"\toprule", head + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}}"]
    if note:
        lines += [r"\par\vspace{2pt}\begin{minipage}{\textwidth}\footnotesize", note, r"\end{minipage}"]
    return "\n".join([*lines, r"\end{table}", ""])


def write_pair(frame: pd.DataFrame, base: Path, columns: Mapping[str, tuple[str, Fmt]], caption: str, label: str, note: Optional[str] = None,
               max_rows: Optional[int] = None) -> list[Path]:
    """``<base>.csv`` (todas las filas y columnas) y ``<base>.tex`` (columnas de ``columns``; primeras ``max_rows`` filas si se indica)."""
    base = Path(base)
    csv_path = write_csv_atomic(frame, base.with_suffix(".csv"))
    tex_path = base.with_suffix(".tex")
    shown = frame if max_rows is None else frame.head(max_rows)
    tex_path.write_text(to_latex(shown, columns, caption, label, note), encoding="utf-8")
    return [csv_path, tex_path]


def with_groups(table: pd.DataFrame, groups: Mapping[str, pd.DataFrame], names: Mapping[str, str]) -> pd.DataFrame:
    """Añade ``group`` (clave), ``group_label``, ``gene_id`` y ``gene_symbol`` a una tabla indexada por ``gene_id`` y ordena por grupo."""
    parts = []
    for key, genes in groups.items():
        sub = table.loc[genes["gene_id"]].copy()
        sub.insert(0, "gene_symbol", genes["gene_symbol"].to_numpy())
        sub.insert(0, "gene_id", genes["gene_id"].to_numpy())
        sub.insert(0, "group_label", names[key])
        sub.insert(0, "group", key)
        parts.append(sub)
    return pd.concat(parts, ignore_index=True)


def write_variance_table(table: pd.DataFrame, base: Path) -> list[Path]:
    """``batch_effect_variance_partition``: porcentaje exacto de varianza por Clase, Centro y residuo para cada gen."""
    columns = {"group_label": ("Grupo", text), "gene_symbol": ("Gen", text), "pct_clase": (r"Clase (\%)", fixed(2)),
               "pct_centro": (r"Centro (\%)", fixed(2)), "pct_residual": (r"Residuo (\%)", fixed(2))}
    note = ("Modelo \\texttt{variancePartition} (REML): $\\text{expresión}_g \\sim (1|\\text{Clase}) + (1|\\text{Centro}) + \\varepsilon$ sobre "
            "$\\log_2(\\text{CPM}_{\\text{TMM}}+1)$; los tres porcentajes de cada gen suman 100\\,\\%.")
    return write_pair(table, base, columns, "Partición de la varianza por gen en la cohorte de desarrollo (n = 532).", "tab:batch_effect_variance_partition", note)


def write_limma_sar_table(table: pd.DataFrame, base: Path) -> list[Path]:
    """``batch_effect_limma_sar``: log2FC y q de Clase y Centro (limma ajustado) y, por gen, SAR marginal (medianas de Z-score) y ``sar_limma`` (ajustado, con log2FC)."""
    columns = {"group_label": ("Grupo", text), "gene_symbol": ("Gen", text), "log2FC_clase": (r"log$_2$FC clase", fixed(2)),
               "q_clase": (r"$q$ clase", scientific), "log2FC_centro": (r"log$_2$FC centro", fixed(2)), "q_centro": (r"$q$ centro", scientific),
               "sar": ("SAR", fixed(2)), "sar_limma": (r"SAR$_{\text{limma}}$", fixed(2))}
    note = ("log$_2$FC: contraste de mayor $|\\text{log}_2\\text{FC}|$ de \\texttt{limma} (\\texttt{lmFit}+\\texttt{eBayes}, diseño $\\sim 0+\\text{Clase}+\\text{Centro}$, "
            "clase contra el resto y centros por pares); $q$ de Benjamini-Hochberg sobre el F-test moderado en todo el transcriptoma. "
            "SAR con las medianas del Z-score; SAR$_{\\text{limma}}$ con los log$_2$FC ajustados.")
    return write_pair(table, base, columns, "Efecto de clase y de centro por gen: log2FC moderado, $q$ y SAR.", "tab:batch_effect_limma_sar", note)


def write_pathways_table(table: pd.DataFrame, base: Path, max_rows: int = 30) -> list[Path]:
    """``gsea_signature_pathways``: rutas significativas (GSEA) con genes de la firma; el LaTeX muestra las ``max_rows`` de menor FDR."""
    columns = {"contrast": ("Clase", text), "collection": ("Colección", text), "term": ("Ruta", pathway_name), "nes": ("NES", fixed(2)),
               "p_adjust": ("FDR", scientific), "signature_genes": ("Genes de la firma", lambda v: text(str(v).replace(";", ", ")))}
    note = f"GSEA (\\texttt{{clusterProfiler}}, BH, FDR $<0{{.}}05$) sobre $S_g=\\text{{sign}}(\\log_2\\text{{FC}})\\,(-\\log_{{10}}p)$; se muestran las {max_rows} de menor FDR (CSV completo)."
    return write_pair(table, base, columns, "Rutas biológicas significativas que contienen genes de la firma de Stabl.", "tab:gsea_signature_pathways", note,
                      max_rows=max_rows)

