"""Experimento 4a: modelo de referencia transcriptómico cromosómico de 4 variables (1p, 19q, cromosoma 7 y cromosoma 10) frente a la firma de Stabl.

Cada variable es la media del Z-score de los genes retenidos situados en el brazo/cromosoma (banda citogenética ``MAP`` de ``org.Hs.eg.db``; los genes
con bandas en brazos distintos se descartan). Por partición el preprocesamiento (``filterByExpr``, TMM, log2 CPM, Z-score) se ajusta con la partición de entrenamiento
(``prepare_fold``) y la regresión logística multinomial (estandarización y ``C`` internos solo con el entrenamiento) se evalúa en la partición de validación. Para el
conjunto de prueba independiente (post hoc, exploratorio) se usa el preprocesador congelado de 06a ajustado con los 532 pacientes de desarrollo.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from glioma.data.batch_audit_data import load_audit_data
from glioma.data.final_test_cohort import load_test_counts
from glioma.data.rna_preprocessor import RnaPreprocessor
from glioma.data.rnaseq_fold import load_tournament_data, prepare_fold
from glioma.evaluation.experimentos_complementarios.baseline_compare import full_metric_row, nb_contrast, test_comparison
from glioma.evaluation.experimentos_complementarios.common import ExperimentContext, md_table, mean_sd, save_table
from glioma.evaluation.experimentos_complementarios.oof import load_test_predictions, proba_columns
from glioma.evaluation.experimentos_complementarios.probes import fit_predict_logreg
from glioma.utils.r_bridge import r_orgdb_cytobands

logger = logging.getLogger(__name__)
REGIONS: Mapping[str, tuple[str, str]] = {"1p": ("1", "p"), "19q": ("19", "q"), "chr7": ("7", ""), "chr10": ("10", "")}
BAND_RE = re.compile(r"^(\d+|X|Y)([pq])")


def gene_arms(gene_ids: list[str]) -> pd.DataFrame:
    """Cromosoma y brazo (``chrom``, ``arm``) de cada gen con una única localización citogenética (los ambiguos o sin banda quedan fuera)."""
    bands = r_orgdb_cytobands(gene_ids)
    rows = []
    for gene, group in bands.groupby("ensembl"):
        parsed = {(m.group(1), m.group(2)) for b in group["band"] if (m := BAND_RE.match(b))}
        if len(parsed) == 1:
            rows.append({"gene_id": gene, "chrom": next(iter(parsed))[0], "arm": next(iter(parsed))[1]})
    return pd.DataFrame(rows).set_index("gene_id")


def region_masks(arms: pd.DataFrame, gene_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Máscara booleana sobre ``gene_ids`` de cada región de :data:`REGIONS`."""
    table = arms.reindex(gene_ids)
    return {name: ((table["chrom"] == chrom) & ((table["arm"] == arm) if arm else True)).to_numpy(dtype=bool) for name, (chrom, arm) in REGIONS.items()}


def region_features(x: np.ndarray, masks: Mapping[str, np.ndarray]) -> np.ndarray:
    """Media del Z-score por región (n x 4)."""
    return np.column_stack([x[:, m].mean(axis=1) for m in masks.values()])


def fold_features(ctx: ExperimentContext, arms: pd.DataFrame) -> list[dict[str, Any]]:
    """Variables cromosómicas por partición (preprocesamiento ajustado solo con la partición de entrenamiento), con caché en ``scratch/``."""
    cache = ctx.scratch / "chrom_features.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return [{"partition_id": int(p["partition_id"]), "f_train": data[f"tr_{p['partition_id']}"], "f_test": data[f"te_{p['partition_id']}"],
                     "n_genes": data[f"ng_{p['partition_id']}"].tolist()} for p in ctx.partitions]
    data = load_tournament_data(ctx.paths, ctx.cfg_r["final_models"]["input_counts"])
    out, arrays = [], {}
    for part in ctx.partitions:
        pid = int(part["partition_id"])
        fold = prepare_fold(data, part["train_patients"], part["test_patients"], ctx.classes, ctx.cfg_r["preprocessing"])
        masks = region_masks(arms, fold.gene_ids)
        out.append({"partition_id": pid, "f_train": region_features(fold.x_train, masks), "f_test": region_features(fold.x_test, masks),
                    "n_genes": [int(m.sum()) for m in masks.values()]})
        arrays.update({f"tr_{pid}": out[-1]["f_train"], f"te_{pid}": out[-1]["f_test"], f"ng_{pid}": np.array(out[-1]["n_genes"])})
        logger.info("Partición %d: genes por región %s", pid, out[-1]["n_genes"])
    np.savez(cache, **arrays)
    return out


def labels_for(ctx: ExperimentContext, part: Mapping[str, Any], key: str) -> np.ndarray:
    """Códigos de clase de los pacientes ``train``/``test`` de una partición."""
    return ctx.patients.loc[part[f"{key}_patients"], "y"].to_numpy(dtype=int)


def run(ctx: ExperimentContext) -> dict[str, Any]:
    """Ejecuta el experimento 4a y devuelve la sección Markdown y las tablas."""
    k, bins = len(ctx.classes), ctx.ece_bins
    audit = load_audit_data(ctx.paths, ctx.cfg_g, ctx.cfg_r)
    all_genes = load_tournament_data(ctx.paths, ctx.cfg_r["final_models"]["input_counts"]).counts.index.tolist()
    arms = gene_arms(all_genes)
    feats = fold_features(ctx, arms)
    rows = []
    for f, part in zip(feats, ctx.partitions):
        p = fit_predict_logreg(f["f_train"], labels_for(ctx, part, "train"), f["f_test"], k, ctx.seed + f["partition_id"])
        rows.append({"partition_id": f["partition_id"], **full_metric_row(labels_for(ctx, part, "test"), p, bins)})
    base = pd.DataFrame(rows).sort_values("partition_id")
    inputs = ctx.cfg_m["fusion"]["inputs"]["rna"]
    ref = pd.read_csv(ctx.paths["tables_dir"] / "rnaseq_tournament_knockoff_metrics_per_partition.csv")
    ref = ref[(ref["group"] == inputs["group"]) & (ref["classifier"] == inputs["classifier"])].sort_values("partition_id")
    contrast = nb_contrast(ctx, base, ref)
    # Conjunto de prueba independiente: preprocesador congelado de 06a (532 pacientes), 4 variables y LR ajustada con el 100 % de desarrollo.
    pre = RnaPreprocessor.load(ctx.paths["final_models_dir"] / "rnaseq")
    masks = region_masks(arms, np.asarray(pre.gene_ids))
    test = load_test_predictions(ctx)
    counts = load_test_counts(ctx.paths, list(test["patient_id"]), pd.Index(pre.tmm_state.gene_ids))
    dev_ids = list(audit.zscore.index)
    x_dev = audit.zscore.reindex(columns=pre.gene_ids).to_numpy()
    if np.isnan(x_dev).any():
        raise ValueError("La matriz Z-score de 06a no contiene todos los genes del preprocesador congelado")
    y_dev = ctx.patients.loc[dev_ids, "y"].to_numpy(dtype=int)
    p_test = fit_predict_logreg(region_features(x_dev, masks), y_dev, region_features(pre.transform(counts), masks), k, ctx.seed)
    y_test = test["y_true"].to_numpy()
    p_rna = proba_columns(test, "rna", ctx.classes, False)
    trows, delta = test_comparison(ctx, y_test, {"4 variables cromosómicas + LR (línea base)": p_test, "Firma de Stabl + LR (definitivo congelado)": p_rna})
    save_table(base.assign(modelo="chrom4_lr"), ctx, "baseline_rna_cromosomica_por_particion")
    save_table(contrast, ctx, "baseline_rna_cromosomica_contraste_nb")
    save_table(pd.DataFrame(trows), ctx, "baseline_rna_cromosomica_test")
    cols = ("auroc", "auprc", "mcc", "f1_macro", "balanced_accuracy")
    cv = [{"modelo": "4 variables cromosómicas + LR", **{m: mean_sd(base[m].mean(), base[m].std()) for m in cols}},
          {"modelo": f"{inputs['group']} + {inputs['classifier']}", **{m: mean_sd(ref[m].mean(), ref[m].std()) for m in cols}}]
    genes = pd.DataFrame(feats)["n_genes"].tolist()
    mean_genes = {name: float(np.mean([g[i] for g in genes])) for i, name in enumerate(REGIONS)}
    md = ["## 4a. Línea base transcriptómica cromosómica (1p, 19q, chr7, chr10)", "",
          "Cuatro variables (media del Z-score de los genes retenidos en cada región; banda citogenética de `org.Hs.eg.db`) con regresión logística "
          f"multinomial; preprocesamiento ajustado en cada partición de entrenamiento. Genes medios por región y partición: {', '.join(f'{a} = {b:.0f}' for a, b in mean_genes.items())}.", "",
          "### Validación 4x5 (media ± sd de las 20 particiones)", "", md_table(pd.DataFrame(cv)), "",
          f"### Contraste `4 variables − {inputs['group']}` (t corregido de Nadeau-Bengio, BH sobre las 6 métricas)", "", md_table(contrast), "",
          "### Conjunto de prueba independiente (N = 134; POST HOC, exploratorio): estimación [IC 95 % bootstrap estratificado, 2000 réplicas]", "", md_table(pd.DataFrame(trows)), "",
          f"Δ AUROC (4 variables − firma) en el test = {delta['delta']:+.4f} (IC 95 % [{delta['ci_lo']:+.4f}, {delta['ci_hi']:+.4f}], p bootstrap pareado = "
          f"{delta['p']:.4f}).", ""]
    return {"markdown": "\n".join(md), "contrast": contrast, "cv": base, "test_delta": delta}
