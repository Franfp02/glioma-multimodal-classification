"""Renderizado de la Tabla 1 (LaTeX ``longtable`` + ``threeparttablex``, Markdown) y exportación triple.

El ``DataFrame`` de la tabla tiene columnas ``Característica``, ``Cohorte Total (N = ..)``, una por clase y
``p-valor``. La estructura jerárquica (sección / variable / nivel) y el contraste aplicado a cada variable
viajan en ``table.attrs["layout"]`` (lista paralela a las filas, ``{"kind": ..., "test": ...}``), de modo que
el CSV exportado queda limpio.

Maquetación LaTeX (solo presentación; no altera datos, categorías ni estadística):

* ``longtable`` multipágina: ``\\caption`` + cabecera en ``\\endfirsthead``, cabecera repetida (con mensaje
  en cursiva) en ``\\endhead``, mensaje de continuación en ``\\endfoot`` y notas en ``\\endlastfoot``.
* Seis columnas ``p{}`` con anchos como fracción de ``\\textwidth`` (``COL_FRACTIONS``): la 1.ª es la de
  etiquetas (``\\RaggedRight``) y absorbe el resto de ``\\textwidth`` (≈ 0.28 nominal + separaciones), de modo que
  la tabla mide ``\\textwidth`` en cualquier página; el resto van centradas.
* Cabeceras en negrita con ``\\makecell`` (el tamaño muestral se toma del nombre de columna, nunca se fija a mano).
* Secciones: ``\\multicolumn{n}{..p{\\textwidth}}`` en negrita entre dos ``\\midrule``; variables en negrita
  y niveles con ``\\quad`` (+ sangría francesa); ``\\addlinespace[2pt]`` entre bloques de variables.
* Notas con ``ThreePartTable``/``TableNotes[flushleft]`` + ``\\insertTableNotes``: un ``\\item`` por
  contraste (``a``, ``b``, ...), uno por frase de la nota general y uno de abreviaturas (sin letra).

Paquetes LaTeX: ``longtable``, ``booktabs``, ``array``, ``ragged2e``, ``threeparttablex``, ``makecell``,
``inputenc`` (utf8).
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

LABEL_COL: str = "Característica"
P_COL: str = "p-valor"
NOT_APPLICABLE: str = "No aplicable"
TEST_ORDER: tuple[str, ...] = ("Kruskal-Wallis", "Chi-cuadrado", "Fisher exacto", "Fisher-Freeman-Halton (Monte Carlo)")

# --- Parámetros de maquetación LaTeX (ajustables aquí) ----------------------------------------------------------------
TABLE_FONT_SIZE: str = r"\footnotesize"  # tamaño de tabla y de notas
TABCOL_SEP: str = "2.5pt"                # \tabcolsep (separación a cada lado de cada columna)
ARRAY_STRETCH: str = "1.15"              # \arraystretch (interlineado de filas)
LT_MARGIN: str = "0pt"                   # \LTleft y \LTright (márgenes laterales de longtable)
NOTES_ITEMSEP: str = "2pt"               # separación entre párrafos de notas
SECTION_SPACE: str = "2pt"               # \addlinespace entre bloques de variables
# Anchos (fracción de \textwidth) de las 6 columnas: característica, total, IDH_WT, IDH_Mut_Noncodel, IDH_Mut_Codel, p.
# La 1.ª columna se calcula como el resto de \textwidth (no desborda aunque la página sea estrecha).
COL_FRACTIONS: tuple[float, ...] = (0.28, 0.13, 0.12, 0.16, 0.14, 0.10)
ABBREVIATIONS: dict[str, str] = {
    "IDH_WT": "gliomas con IDH de tipo salvaje",
    "IDH_Mut_Noncodel": "gliomas con IDH mutante sin codeleción 1p/19q",
    "IDH_Mut_Codel": "gliomas con IDH mutante y codeleción 1p/19q",
}
CONTINUED_HEAD: str = "(continuación)"
CONTINUED_FOOT: str = "(continúa en la página siguiente)"
PACKAGES_COMMENT: str = (r"% Paquetes: \usepackage{longtable}  \usepackage{booktabs}  \usepackage{array}  "
                         r"\usepackage{ragged2e}  \usepackage{threeparttablex}  \usepackage{makecell}  "
                         r"\usepackage[utf8]{inputenc}")
_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "–": "--", "—": "---"}
_P_PATTERN = re.compile(r"^p ([<>=]) (\d\.\d+)$")
_HEADER_PATTERN = re.compile(r"^(.*) \(([Nn]) = (\d+)\)$")
_SENTENCE_SPLIT = re.compile(r"(?<=\.)\s+(?=[A-ZÁÉÍÓÚÑ])")
_KEEP_RAW = re.compile(r"(\$[^$]*\$|\\,)")  # tramos que ``tex_escape_math`` no escapa (matemática y espacio fino)


def tex_escape(text: str) -> str:
    """Escapa caracteres especiales de LaTeX (y convierte los guiones medio y largo en ``--`` y ``---``)."""
    return "".join(_TEX_SPECIAL.get(ch, ch) for ch in str(text))


def tex_escape_math(text: str) -> str:
    """Como :func:`tex_escape`, pero respeta los tramos matemáticos ``$...$`` y el espacio fino ``\\,``.

    Permite etiquetas y notas con ``$40\\times$``, ``$\\mu$m`` o miles ``79\\,679`` sin perder el escapado del resto.
    """
    return "".join(part if i % 2 else tex_escape(part) for i, part in enumerate(_KEEP_RAW.split(str(text))))


def md_escape(text: str) -> str:
    """Escapa ``|`` y ``_`` para tablas Markdown."""
    return str(text).replace("|", r"\|").replace("_", r"\_")


def executed_tests(table: pd.DataFrame) -> list[str]:
    """Contrastes realmente ejecutados en la tabla, en orden canónico (``TEST_ORDER``)."""
    used = {item["test"] for item in table.attrs["layout"]}
    return [t for t in TEST_ORDER if t in used]


def test_marks(table: pd.DataFrame) -> dict[str, str]:
    """Letra de nota al pie (``a``, ``b``...) de cada contraste ejecutado."""
    return {test: chr(ord("a") + i) for i, test in enumerate(executed_tests(table))}


def _tex_cell(cell: str) -> str:
    """Celda de datos escapada. ``mediana [RIQ]`` no lleva salto forzado: LaTeX lo parte solo si no cabe."""
    return tex_escape_math(cell)


def _header_lines(name: str) -> list[str]:
    """Líneas de una cabecera (``_`` se sustituye por ``-``), una por palabra y, si hay ≥ 2 guiones, corte tras el último.

    ``IDH_Mut_Noncodel`` produce ``["IDH-Mut-", "Noncodel"]`` y ``Cohorte Total`` produce ``["Cohorte", "Total"]``.
    """
    lines: list[str] = []
    for word in name.replace("_", "-").split():
        cut = word.rfind("-") + 1
        lines += [word[:cut], word[cut:]] if word.count("-") >= 2 and 0 < cut < len(word) else [word]
    return lines


def _tex_header(column: str) -> str:
    """Cabecera centrada y en negrita con ``\\makecell``; el tamaño muestral (``N``/``n``) se extrae del nombre.

    ``IDH_WT (n = 257)`` produce ``\\makecell[c]{\\textbf{IDH-WT} \\\\ ($n = 257$)}``.
    """
    match = _HEADER_PATTERN.match(column)
    name = match.group(1) if match else column
    parts = [rf"\textbf{{{tex_escape(line)}}}" for line in _header_lines(name)]
    if match:
        parts.append(rf"(${match.group(2)} = {match.group(3)}$)")
    body = r" \\ ".join(parts)
    return rf"\multicolumn{{1}}{{c}}{{\makecell[c]{{{body}}}}}"


def _col_fractions(n_columns: int, has_p: bool = True) -> list[float]:
    """Fracciones de ``\\textwidth`` de las columnas 2..n.

    Con ``n = 6`` y p-valor son ``COL_FRACTIONS[1:]``; con otro número de columnas se reparte el ancho de datos por
    igual. Sin columna ``p-valor`` (``has_p=False``) las columnas de datos absorben su ancho para que la suma de
    fracciones (y por tanto el ancho de la 1.ª columna) no cambie.
    """
    n_data = max(n_columns - 1 - int(has_p), 1)
    data_total = sum(COL_FRACTIONS[1:-1])
    base = list(COL_FRACTIONS[1:-1]) if n_data == len(COL_FRACTIONS) - 2 else [data_total / n_data] * n_data
    if not has_p:
        return [f * sum(COL_FRACTIONS[1:]) / data_total for f in base]
    return base + [COL_FRACTIONS[-1]]


def _column_spec(n_columns: int, has_p: bool = True) -> str:
    """Especificación ``p{}``: 1.ª columna ``\\RaggedRight`` (resto de ``\\textwidth``) y las demás centradas.

    Ancho de la 1.ª = ``\\textwidth`` - ``2(n-1)\\tabcolsep`` (sin relleno exterior, ``@{}``) - suma de las demás.
    """
    fractions = _col_fractions(n_columns, has_p)
    first = rf"\dimexpr\textwidth-{2 * (n_columns - 1)}\tabcolsep-{sum(fractions):.3f}\textwidth\relax"
    centered = r">{\centering\arraybackslash}"
    return ("@{}" + r">{\RaggedRight\arraybackslash}" + f"p{{{first}}}"
            + "".join(centered + rf"p{{{f:.3f}\textwidth}}" for f in fractions) + "@{}")


def _tex_p(cell: str, mark: str = "") -> str:
    """Celda del p-valor en modo matemático; la marca ``\\tnote`` va unida (``\\mbox``) para que no se separe del valor."""
    match = _P_PATTERN.match(cell)
    text = f"$p {match.group(1)} {match.group(2)}$" if match else tex_escape(cell)
    return rf"\mbox{{{text}\tnote{{{mark}}}}}" if mark and cell else text


def _note_paragraphs(general_note: str) -> list[str]:
    """Divide la nota general en párrafos (una frase cada uno) y los escapa."""
    return [tex_escape_math(sentence) for sentence in _SENTENCE_SPLIT.split(general_note.strip()) if sentence]


def _abbreviation_note(columns: list[str]) -> str:
    """Párrafo de abreviaturas solo con las clases presentes en las columnas de la tabla ('' si no hay ninguna)."""
    names = [_HEADER_PATTERN.sub(r"\1", c) for c in columns]
    items = [f"{tex_escape(n.replace('_', '-'))}, {ABBREVIATIONS[n]}" for n in names if n in ABBREVIATIONS]
    return rf"\textit{{Abreviaturas:}} {'; '.join(items)}." if items else ""


def _table_notes(columns: list[str], marks: dict[str, str], notes_tex: dict[str, str], general_note: str) -> list[str]:
    """Entorno ``TableNotes[flushleft]``: contrastes con letra y párrafos generales/abreviaturas sin letra."""
    lines = [r"\begin{TableNotes}[flushleft]", TABLE_FONT_SIZE, rf"\setlength{{\itemsep}}{{{NOTES_ITEMSEP}}}"]
    lines += [rf"\item[{mark}] {notes_tex[test]}" for test, mark in marks.items()]
    lines += [rf"\item[] {paragraph}" for paragraph in _note_paragraphs(general_note)]
    abbreviations = _abbreviation_note(columns)
    return lines + ([rf"\item[] {abbreviations}"] if abbreviations else []) + [r"\end{TableNotes}"]


def _table_rows(table: pd.DataFrame, marks: dict[str, str]) -> list[str]:
    """Filas del cuerpo: secciones entre ``\\midrule``, variables en negrita y niveles con sangría."""
    columns, layout = list(table.columns), table.attrs["layout"]
    has_p = P_COL in columns
    span = (rf"\multicolumn{{{len(columns)}}}{{@{{}}>{{\RaggedRight\arraybackslash}}p{{\textwidth}}@{{}}}}")
    lines: list[str] = []
    first_section = after_section = True
    for (_, row), item, following in zip(table.iterrows(), layout, layout[1:] + [{"kind": ""}]):
        name = tex_escape_math(row[LABEL_COL].strip())
        if item["kind"] == "section":
            lines += [] if first_section else [r"\midrule"]
            lines += [rf"{span}{{\textbf{{{name}}}}} \\*", r"\midrule"]
            first_section, after_section = False, True
            continue
        if item["kind"] == "variable":
            lines += [] if after_section else [rf"\addlinespace[{SECTION_SPACE}]"]
            label = rf"\textbf{{{name}}}"
        else:  # nivel: sangría `\quad` + sangría francesa para que las líneas partidas conserven el margen
            label = rf"\hangindent=1em\quad {name}"
        after_section = False
        cells = [label] + [_tex_cell(row[c]) for c in columns[1:-1 if has_p else None]]
        if has_p:
            cells.append(_tex_p(row[P_COL], marks.get(item["test"], "")))
        keep = item["kind"] == "variable" and following["kind"] == "level"  # no separar variable y sus niveles
        lines.append(" & ".join(cells) + (r" \\*" if keep else r" \\"))
    return lines


def to_latex(table: pd.DataFrame, caption_tex: str, label: str, notes_tex: dict[str, str], general_note: str) -> str:
    """Tabla multipágina completa: ``longtable`` dentro de ``ThreePartTable`` con ``TableNotes[flushleft]``.

    Los ajustes de formato (``\\footnotesize``, ``\\tabcolsep``, ``\\arraystretch``, ``\\LTleft``/``\\LTright``)
    se limitan a un grupo. Solo se emiten notas de los contrastes realmente ejecutados (``notes_tex``), más la nota
    general (un párrafo por frase) y las abreviaturas de las clases presentes; las notas generales no llevan letra.
    """
    columns, marks = list(table.columns), test_marks(table)
    n = len(columns)
    has_p = P_COL in columns
    head = [r"\toprule", " & ".join(_tex_header(c) for c in columns) + r" \\", r"\midrule"]
    cont_head = rf"\multicolumn{{{n}}}{{@{{}}l@{{}}}}{{\textit{{\tablename~\thetable{{}} {CONTINUED_HEAD}}}}} \\"
    cont_foot = rf"\multicolumn{{{n}}}{{r}}{{\textit{{{CONTINUED_FOOT}}}}} \\"
    lines = [PACKAGES_COMMENT, r"\begingroup", TABLE_FONT_SIZE, rf"\setlength{{\tabcolsep}}{{{TABCOL_SEP}}}",
             rf"\renewcommand{{\arraystretch}}{{{ARRAY_STRETCH}}}",
             rf"\setlength{{\LTleft}}{{{LT_MARGIN}}}", rf"\setlength{{\LTright}}{{{LT_MARGIN}}}",
             r"\begin{ThreePartTable}", *_table_notes(columns, marks, notes_tex, general_note),
             rf"\begin{{longtable}}{{{_column_spec(n, has_p)}}}",
             rf"\caption{{{caption_tex}}}\label{{{label}}} \\", *head, r"\endfirsthead",
             cont_head, *head, r"\endhead",
             r"\midrule", cont_foot, r"\bottomrule", r"\endfoot",
             r"\bottomrule", r"\insertTableNotes", r"\endlastfoot",
             *_table_rows(table, marks),
             r"\end{longtable}", r"\end{ThreePartTable}", r"\endgroup"]
    return "\n".join(lines) + "\n"


def to_markdown(table: pd.DataFrame, caption_md: str, notes_md: dict[str, str], general_note: str) -> str:
    """Tabla en Markdown (pipe table) con superíndices ``<sup>`` y las mismas notas que el LaTeX."""
    columns, layout, marks = list(table.columns), table.attrs["layout"], test_marks(table)
    out = [f"**{caption_md}**", "", "| " + " | ".join(md_escape(c) for c in columns) + " |",
           "|:--|" + ":-:|" * (len(columns) - 1)]
    for (_, row), item in zip(table.iterrows(), layout):
        name = md_escape(row[LABEL_COL].strip())
        if item["kind"] == "section":
            out.append(f"| *{name}* |" + " |" * (len(columns) - 1))
            continue
        cells = [f"**{name}**" if item["kind"] == "variable" else "&emsp;" + name]
        cells += [md_escape(row[c]) for c in columns[1:-1]]
        cells.append(md_escape(row[P_COL]) + (f"<sup>{marks[item['test']]}</sup>" if item["test"] in marks and row[P_COL] else ""))
        out.append("| " + " | ".join(cells) + " |")
    out += [""] + [f"<sup>{mark}</sup> {notes_md[test]}  " for test, mark in marks.items()] + ["", general_note, ""]
    return "\n".join(out)


def export_table1(table: pd.DataFrame, latex: str, markdown: str, tex_path: Path, csv_path: Path,
                  md_path: Path) -> None:
    """Escribe la Tabla 1 en LaTeX (``.tex``), CSV (UTF-8 con BOM, abre bien en Excel) y Markdown."""
    for path in (tex_path, csv_path, md_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(latex, encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
