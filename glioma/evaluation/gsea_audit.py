"""GSEA multiclase del transcriptoma completo (cohorte de desarrollo) y proyección de la firma de Stabl sobre las rutas significativas.

* **Ranking** ``S_g = sign(log2FC) * (-log10 p)`` por contraste ``<clase>_vs_rest`` de ``limma`` (ajustado por centro; transcriptoma completo).
  Los genes se identifican por símbolo HGNC; si varios ``gene_id`` comparten símbolo se conserva el de mayor ``|S_g|``.
* **GSEA** por clase y colección (Hallmark, GO BP) con ``clusterProfiler`` a través de :func:`glioma.utils.r_bridge.r_gsea` (BH por llamada).
* **Mapeo**: rutas con FDR < umbral que contienen genes de la firma (pertenencia al conjunto y al *leading edge*).
* **Curvas de ES** (suma acumulada ponderada del GSEA clásico) para las figuras; coinciden con el ``enrichmentScore`` de R.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from glioma.utils.r_bridge import r_gsea

P_FLOOR = 1e-300


def rank_statistic(logfc: pd.Series, p: pd.Series, symbols: pd.Series) -> pd.Series:
    """``S_g = sign(log2FC) * (-log10 p)`` indexado por símbolo y ordenado de mayor a menor.

    Se descartan los símbolos vacíos. Si varios identificadores comparten símbolo HGNC, se conserva el de mayor ``|S_g|``,
    manteniendo su signo original.
    """
    stat = np.sign(logfc) * -np.log10(p.clip(lower=P_FLOOR))
    frame = pd.DataFrame({"symbol": symbols.reindex(stat.index).to_numpy(), "s": stat.to_numpy()}).dropna()
    frame = frame[frame["symbol"].astype(str) != ""]
    frame = frame.assign(a=frame["s"].abs()).sort_values("a", ascending=False, kind="mergesort").drop_duplicates("symbol")
    return frame.set_index("symbol")["s"].sort_values(ascending=False, kind="mergesort")


def class_rankings(limma_res: Mapping[str, Any], classes: Sequence[str], symbols: pd.Series) -> dict[str, pd.Series]:
    """Un ranking ``S_g`` por clase (contraste de cada clase frente al resto)."""
    return {c: rank_statistic(limma_res["logfc"][f"{c}_vs_rest"], limma_res["p"][f"{c}_vs_rest"], symbols) for c in classes}


def run_gsea_all(rankings: Mapping[str, pd.Series], collections: Mapping[str, pd.DataFrame], gsea_cfg: Mapping[str, Any], seed: int) -> pd.DataFrame:
    """GSEA de cada (clase, colección); devuelve todas las rutas con ``contrast``, ``collection`` y ``significant`` (FDR < umbral)."""
    frames = []
    for contrast, ranking in rankings.items():
        for name, term2gene in collections.items():
            res = r_gsea(ranking, term2gene, gsea_cfg["min_size"], gsea_cfg["max_size"], gsea_cfg["permutations"], seed, gsea_cfg["exponent"])
            frames.append(res.assign(contrast=contrast, collection=name))
    out = pd.concat(frames, ignore_index=True)
    out["significant"] = out["p_adjust"] < gsea_cfg["fdr_threshold"]
    return out[["contrast", "collection", "term", "set_size", "es", "nes", "pvalue", "p_adjust", "significant", "core_enrichment"]]


def map_signature_to_pathways(gsea: pd.DataFrame, collections: Mapping[str, pd.DataFrame], signature: pd.DataFrame,
                              fdr_threshold: float) -> pd.DataFrame:
    """Rutas significativas (FDR < umbral) que contienen genes de la firma.

    Args:
        gsea: Salida de :func:`run_gsea_all`.
        collections: Conjuntos de genes por colección (``term``/``gene``).
        signature: Genes de la firma (``gene_id``, ``gene_symbol``).
        fdr_threshold: Umbral de FDR.

    Returns:
        Una fila por (clase, colección, ruta) con ``nes``, ``p_adjust``, ``signature_genes`` (pertenecen al conjunto) y
        ``signature_leading_edge`` (además están en el conjunto *leading edge*), ordenada por FDR y |NES|.
    """
    members = {name: table.groupby("term")["gene"].agg(set).to_dict() for name, table in collections.items()}
    symbols = list(signature["gene_symbol"])
    rows = []
    for r in gsea[gsea["p_adjust"] < fdr_threshold].itertuples(index=False):
        inside = [s for s in symbols if s in members[r.collection].get(r.term, ())]
        if inside:
            edge = set(str(r.core_enrichment).split("/"))
            rows.append({"contrast": r.contrast, "collection": r.collection, "term": r.term, "set_size": r.set_size, "es": r.es, "nes": r.nes,
                         "p_adjust": r.p_adjust, "n_signature_genes": len(inside), "signature_genes": ";".join(inside),
                         "signature_leading_edge": ";".join(s for s in inside if s in edge)})
    columns = ["contrast", "collection", "term", "set_size", "es", "nes", "p_adjust", "n_signature_genes", "signature_genes", "signature_leading_edge"]
    out = pd.DataFrame(rows, columns=columns)
    return out.sort_values(["p_adjust", "nes"], key=lambda s: s if s.name == "p_adjust" else -s.abs(), kind="mergesort").reset_index(drop=True)


def signature_gene_mapping(signature: pd.DataFrame, rankings: Mapping[str, pd.Series], collections: Mapping[str, pd.DataFrame],
                           mapped: pd.DataFrame) -> pd.DataFrame:
    """Una fila por gen de la firma: presencia en los rankings, ``S_g`` por clase y nº de conjuntos / rutas significativas que lo contienen."""
    sets_per_gene = pd.concat([t.assign(collection=n) for n, t in collections.items()]).groupby("gene")["term"].nunique()
    rows = []
    for g in signature.itertuples(index=False):
        n_sig = int(mapped["signature_genes"].str.split(";").map(lambda items, s=g.gene_symbol: s in items).sum()) if len(mapped) else 0
        rows.append({"gene_id": g.gene_id, "gene_symbol": g.gene_symbol, "in_ranking": all(g.gene_symbol in r.index for r in rankings.values()),
                     **{f"S_{c}": float(r.get(g.gene_symbol, np.nan)) for c, r in rankings.items()},
                     "n_sets": int(sets_per_gene.get(g.gene_symbol, 0)), "n_significant_pathways": n_sig})
    return pd.DataFrame(rows)


def es_curve(ranking: pd.Series, members: set[str], exponent: float = 1.0) -> dict[str, Any]:
    """Suma acumulada del GSEA clásico: ``running`` (por posición), ``hits`` (posiciones de los miembros) y ``es`` (extremo de mayor |valor|)."""
    ordered = ranking.sort_values(ascending=False, kind="mergesort")
    hit = ordered.index.isin(members)
    if hit.sum() == 0 or (~hit).sum() == 0:
        raise ValueError("el conjunto de genes no intersecta el ranking o lo contiene entero")
    weight = np.abs(ordered.to_numpy()) ** exponent * hit
    running = np.cumsum(weight / weight.sum() - (~hit) / (~hit).sum())
    extreme = int(np.argmax(np.abs(running)))
    return {"running": running, "hits": np.flatnonzero(hit), "es": float(running[extreme]), "peak": extreme, "n": len(ordered)}


def select_pathways(mapped: pd.DataFrame, n: int, keys: Sequence[str] = ("contrast", "collection")) -> pd.DataFrame:
    """``n`` rutas con genes de la firma, diversificadas por ``keys``.

    Se prefieren las rutas con algún gen de la firma en el conjunto *leading edge* (si las hay). En una primera pasada se toma la de menor FDR de cada
    combinación distinta de ``keys`` (p. ej. clase y colección, o conjunto de genes de la firma) y después se completa por FDR, de modo que la
    figura no se llene de rutas casi idénticas.
    """
    pool = mapped[mapped["signature_leading_edge"] != ""] if (mapped["signature_leading_edge"] != "").any() else mapped
    pool = pool.drop_duplicates(["collection", "term", "contrast"])
    first = pool.drop_duplicates(list(keys))
    rest = pool.drop(first.index)
    return pd.concat([first, rest]).head(n).sort_values("p_adjust", kind="mergesort").reset_index(drop=True)
