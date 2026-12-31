"""Limpieza estructural de la anotación génica (independiente de la clase y del split, salvo el desempate por mediana).

Orden de las operaciones (``preprocessing`` de ``config_rnaseq.yaml``):

1. Quitar la versión de Ensembl (``ENSG00000138413.12`` pasa a ``ENSG00000138413``; ``..._PAR_Y`` conserva el sufijo).
2. Duplicados de ID: conservar la entrada con mayor expresión mediana **solo en muestras de entrenamiento**.
3. Biotipos permitidos (``protein_coding``, ``lncRNA``).
4. Símbolo HGNC válido (``org.Hs.eg.db``, sin red) y desempate de símbolos repetidos con el mismo criterio. Un gen sin
   símbolo por su ID Ensembl se recupera si su ``gene_name`` de GENCODE es un símbolo oficial vigente (el ID Ensembl cambió
   entre versiones) y no está ya asignado a otro gen; los ``_PAR_Y`` y los nombres de clon (``RP11-...``) nunca se recuperan.

Los genes ``_PAR_Y`` no son IDs Ensembl válidos tras quitar la versión, de modo que quedan fuera por el paso 4: se
conserva la copia de la región pseudoautosómica en chrX.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Optional, Sequence

import numpy as np
import pandas as pd

from glioma.utils.r_bridge import r_orgdb_official_symbols, r_orgdb_symbols

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r"\.\d+")
SymbolMapper = Callable[[Sequence[str]], pd.DataFrame]


@dataclass
class CleaningResult:
    """Salida de :func:`clean_gene_annotation`."""

    counts: pd.DataFrame                         # genes limpios x muestras
    annotation: pd.DataFrame                     # gene_id, gene_symbol, gene_type, gencode_gene_name
    steps: dict[str, int] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


def strip_ensembl_version(ids: Sequence[str]) -> list[str]:
    """Elimina el número de versión de cada ID de Ensembl."""
    return [_VERSION_RE.sub("", gene_id) for gene_id in ids]


def _keep_max_median(counts: pd.DataFrame, key: pd.Series, train_samples: Sequence[str]) -> pd.Series:
    """Máscara booleana que conserva, por cada valor de ``key``, la fila con mayor mediana en ``train_samples``."""
    medians = counts[list(train_samples)].median(axis=1)
    order = pd.DataFrame({"key": key.to_numpy(), "median": medians.to_numpy(), "pos": range(len(key))})
    best = order.sort_values(["median", "pos"], ascending=[False, True]).drop_duplicates("key")["pos"]
    mask = pd.Series(False, index=counts.index)
    mask.iloc[best.to_numpy()] = True
    return mask


def orgdb_symbol_mapper(ensembl_ids: Sequence[str]) -> pd.DataFrame:
    """Mapeador por defecto de ``ENSEMBL`` a ``SYMBOL`` con ``org.Hs.eg.db`` vía R."""
    return r_orgdb_symbols(ensembl_ids)


def orgdb_official_symbols() -> set[str]:
    """Símbolos oficiales de ``org.Hs.eg.db`` (proveedor por defecto de la recuperación por nombre GENCODE)."""
    return r_orgdb_official_symbols()


def _recover_symbols(ids: pd.Index, symbols: pd.Series, gencode_names: pd.Series, official: Collection[str]) -> pd.Series:
    """Rellena símbolos ausentes con el ``gene_name`` de GENCODE si es oficial, no es ``_PAR_Y`` y no está ya asignado."""
    assigned = set(symbols.dropna())
    recovered = {}
    for gene_id, name in gencode_names.items():
        if pd.isna(symbols[gene_id]) and not str(gene_id).endswith("_PAR_Y") and name in official and name not in assigned:
            recovered[gene_id] = name
            assigned.add(name)
    return pd.Series(recovered, dtype="object")


def _choose_symbols(ids: pd.Index, gencode_names: pd.Series, mapping: pd.DataFrame) -> pd.Series:
    """Símbolo único por ID: si hay varios candidatos, el que coincide con ``gene_name`` de GENCODE; si no, ninguno."""
    chosen: dict[str, str] = {}
    for ens, group in mapping.groupby("ensembl"):
        symbols = sorted(set(group["symbol"]))
        if len(symbols) == 1:
            chosen[ens] = symbols[0]
        elif gencode_names.get(ens) in symbols:
            chosen[ens] = gencode_names[ens]
    return pd.Series([chosen.get(i) for i in ids], index=ids, dtype="object")


def clean_gene_annotation(counts: pd.DataFrame, annotation: pd.DataFrame, allowed_biotypes: Sequence[str],
                          train_samples: Sequence[str], require_valid_hgnc: bool = True,
                          symbol_mapper: SymbolMapper = orgdb_symbol_mapper, remove_version: bool = True,
                          official_symbols: Optional[Collection[str]] = None) -> CleaningResult:
    """Aplica la limpieza estructural de genes sobre la matriz completa (train + test) sin leer su expresión.

    Solo el desempate de duplicados usa expresión, y únicamente la de ``train_samples``.

    Args:
        counts: Matriz genes x muestras indexada por ``gene_id`` con versión.
        annotation: ``gene_name`` y ``gene_type`` indexados por ``gene_id`` (mismo orden que ``counts``).
        allowed_biotypes: Biotipos a conservar.
        train_samples: Columnas de entrenamiento (única fuente para las medianas).
        require_valid_hgnc: Si es True exige símbolo oficial.
        symbol_mapper: Función que recibe ``ids`` y devuelve un ``DataFrame`` con ``ensembl`` y ``symbol`` (inyectable en pruebas).
        remove_version: Elimina el sufijo de versión.
        official_symbols: Si se da, activa la recuperación de símbolos por ``gene_name`` de GENCODE.

    Returns:
        :class:`CleaningResult` con la matriz y la anotación limpias y el recuento de genes por paso.
    """
    ids = strip_ensembl_version(counts.index) if remove_version else list(counts.index)
    work = counts.copy()
    work.index = pd.Index(ids, name="gene_id")
    ann = annotation.copy()
    ann.index = work.index
    steps = {"input": len(work)}
    details: dict[str, Any] = {"par_y_ids": int(work.index.str.endswith("_PAR_Y").sum())}

    dup_ids = work.index.duplicated(keep=False)
    details["duplicated_ensembl_ids"] = int(dup_ids.sum())
    if dup_ids.any():
        mask = _keep_max_median(work, pd.Series(work.index, index=work.index), train_samples)
        work, ann = work[mask.to_numpy()], ann[mask.to_numpy()]
    steps["after_id_dedup"] = len(work)

    keep_biotype = ann["gene_type"].isin(list(allowed_biotypes)).to_numpy()
    work, ann = work[keep_biotype], ann[keep_biotype]
    steps["after_biotype"] = len(work)

    mapping = symbol_mapper(list(work.index))
    symbols = _choose_symbols(work.index, ann["gene_name"], mapping)
    source = pd.Series(np.where(symbols.notna(), "orgdb_ensembl", ""), index=work.index, dtype="object")
    details["genes_without_symbol_by_ensembl_id"] = int(symbols.isna().sum())
    if official_symbols is not None:
        recovered = _recover_symbols(work.index, symbols, ann["gene_name"], official_symbols)
        if len(recovered):
            symbols.loc[recovered.index] = recovered
            source.loc[recovered.index] = "gencode_name_official"
        details["symbols_recovered_from_gencode_name"] = int(len(recovered))
    details["genes_without_valid_hgnc"] = int(symbols.isna().sum())
    if require_valid_hgnc:
        valid = symbols.notna().to_numpy()
        work, ann, symbols, source = work[valid], ann[valid], symbols[valid], source[valid]
    steps["after_hgnc"] = len(work)

    dup_symbols = symbols.duplicated(keep=False)
    details["genes_with_duplicated_symbol"] = int(dup_symbols.sum())
    if dup_symbols.any():
        mask = _keep_max_median(work, symbols.reset_index(drop=True), train_samples).to_numpy()
        work, ann, symbols, source = work[mask], ann[mask], symbols[mask], source[mask]
    steps["after_symbol_dedup"] = len(work)
    details["symbol_equals_gencode_name_fraction"] = float((symbols == ann["gene_name"]).mean()) if len(work) else 0.0

    out_ann = pd.DataFrame({"gene_id": work.index, "gene_symbol": symbols.to_numpy(), "gene_type": ann["gene_type"].to_numpy(),
                            "gencode_gene_name": ann["gene_name"].to_numpy(), "symbol_source": source.to_numpy()})
    logger.info("Limpieza de genes: %s | detalle: %s", steps, details)
    return CleaningResult(counts=work, annotation=out_ann, steps=steps, details=details)
