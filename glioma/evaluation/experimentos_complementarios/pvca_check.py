"""Experimento 1: origen del 2,0 % residual del PVCA y ANOVA de las primeras componentes principales frente a la clase molecular.

El PVCA original (``glioma/evaluation/pvca.py``, ``run_pvca``) retiene las ``k`` primeras PCs hasta acumular el 70 % de la varianza, ajusta un
``lmer`` por PC, normaliza las varianzas de cada PC a fracciones que suman 1 y las promedia con pesos ``ratio[:k] / sum(ratio[:k])``. Por
construcción, el 30 % de la varianza de las PCs descartadas queda FUERA del denominador: el 2,04 % es el residuo medio DENTRO de las ``k`` PCs
retenidas, no el residuo sobre la varianza total. Aquí se reproduce el cálculo con la matriz congelada de 06a (532 pacientes), se extiende a más
PCs y se complementa con ANOVA de efectos fijos (``PC ~ Clase``, ``~ Clase + Centro``, ``~ Clase + Centro + TSS``).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import orth

from glioma.data.batch_audit_data import load_audit_data
from glioma.data.rnaseq_preproc import zscore_columns
from glioma.evaluation.experimentos_complementarios.common import ExperimentContext, md_table, save_table
from glioma.evaluation.pvca import n_components_for_threshold
from glioma.utils.r_bridge import r_lmm_variance_components, r_lmm_variance_matrix

logger = logging.getLogger(__name__)
TERMS = ("Clase_Molecular", "Centro_Secuenciacion", "TSS")
PUBLISHED = {"Clase_Molecular": 73.72478612833666, "Centro_Secuenciacion": 20.552197438080704, "TSS": 3.6856632475241105,
             "Residual": 2.0373531860585437}


def pca_scores(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Autovalores (descendentes) y puntuaciones ``vectors * sqrt(eigenvalues)`` de las PCs con varianza no nula (vía matriz de Gram, como el PVCA)."""
    eigenvalues, vectors = np.linalg.eigh(z @ z.T)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = np.clip(eigenvalues[order], 0, None), vectors[:, order]
    rank = int((eigenvalues > 1e-9 * eigenvalues[0]).sum())
    return eigenvalues[:rank], vectors[:, :rank] * np.sqrt(eigenvalues[:rank])


def dummies(labels: Sequence[str]) -> np.ndarray:
    """Variables indicadoras (sin la primera categoría) de un factor."""
    return pd.get_dummies(pd.Series(list(labels)), drop_first=True).to_numpy(dtype=float)


def fixed_effects_r2(scores: np.ndarray, factors: Sequence[Sequence[str]]) -> tuple[np.ndarray, int]:
    """R² por PC del modelo lineal aditivo con los factores dados y los grados de libertad del modelo (rango del diseño centrado)."""
    design = np.hstack([dummies(f) for f in factors])
    basis = orth(design - design.mean(axis=0))
    centred = scores - scores.mean(axis=0)
    explained = ((basis.T @ centred) ** 2).sum(axis=0)
    return explained / (centred ** 2).sum(axis=0), basis.shape[1]


def one_way_anova(pc: np.ndarray, labels: Sequence[str]) -> dict[str, float]:
    """ANOVA de un factor de una PC: ``eta^2`` (fracción explicada), residuo, ``F``, grados de libertad y valor ``p``."""
    labels = np.asarray(labels)
    levels = np.unique(labels)
    total = float(((pc - pc.mean()) ** 2).sum())
    between = float(sum((labels == g).sum() * (pc[labels == g].mean() - pc.mean()) ** 2 for g in levels))
    df1, df2 = len(levels) - 1, len(pc) - len(levels)
    f_stat = (between / df1) / ((total - between) / df2)
    return {"eta2": between / total, "residual": 1 - between / total, "F": f_stat, "df1": df1, "df2": df2, "p": float(stats.f.sf(f_stat, df1, df2))}


def pvca_aggregate(variances: np.ndarray, ratio: np.ndarray, k: int, terms: Sequence[str]) -> pd.Series:
    """Réplica exacta de la agregación de ``run_pvca`` (porcentajes por factor y residual) para las primeras ``k`` PCs."""
    var = variances[:k]
    ok = ~np.isnan(var).any(axis=1)
    ok[ok] = var[ok].sum(axis=1) > 0
    fractions = var[ok] / var[ok].sum(axis=1, keepdims=True)
    weights = ratio[:k][ok] / ratio[:k][ok].sum()
    return pd.Series((weights[:, None] * fractions).sum(axis=0) * 100.0, index=[*terms, "Residual"])


def run(ctx: ExperimentContext, max_pcs_lmm: int = 600) -> dict[str, Any]:
    """Ejecuta el experimento 1 y devuelve el texto Markdown de la sección y las tablas generadas."""
    data = load_audit_data(ctx.paths, ctx.cfg_g, ctx.cfg_r)
    zs = ctx.cfg_r["preprocessing"]["zscore_scaling"]
    z, _, _ = zscore_columns(data.log_cpm.to_numpy(), zs["with_mean"], zs["with_std"])
    eigenvalues, scores = pca_scores(z)
    ratio = eigenvalues / eigenvalues.sum()
    threshold = float(ctx.cfg_r["quality_control_eda"]["pvca"]["variance_threshold"])
    k = n_components_for_threshold(ratio, threshold)
    meta = pd.DataFrame({"Clase_Molecular": data.meta["Clase_Molecular"].to_numpy(), "Centro_Secuenciacion": data.meta["Centro_Secuenciacion"].to_numpy(),
                         "TSS": ctx.patients.loc[data.log_cpm.index, "TSS"].to_numpy()})
    models = {"Clase": ["Clase_Molecular"], "Centro": ["Centro_Secuenciacion"], "TSS": ["TSS"], "Clase+Centro": ["Clase_Molecular", "Centro_Secuenciacion"],
              "Clase+Centro+TSS": list(TERMS)}
    r2: dict[str, np.ndarray] = {}
    dof: dict[str, int] = {}
    for name, cols in models.items():
        r2[name], dof[name] = fixed_effects_r2(scores, [meta[c] for c in cols])
    # --- ANOVA de un factor por PC (Clase) ---
    rows = []
    for j in range(k):
        a = one_way_anova(scores[:, j], meta["Clase_Molecular"])
        rows.append({"PC": j + 1, "var_PC_%": ratio[j] * 100, "eta2_clase_%": a["eta2"] * 100, "residuo_%": a["residual"] * 100, "F": a["F"], "p": a["p"],
                     "R2_Clase+Centro_%": r2["Clase+Centro"][j] * 100, "R2_Clase+Centro+TSS_%": r2["Clase+Centro+TSS"][j] * 100})
    per_pc = pd.DataFrame(rows)
    save_table(per_pc, ctx, "pvca_anova_por_pc")
    pc1 = one_way_anova(scores[:, 0], meta["Clase_Molecular"])
    # --- Agregados de efectos fijos: sobre las k PCs retenidas (renormalizado) y sobre la varianza TOTAL ---
    agg = []
    for name in models:
        w_k = ratio[:k] / ratio[:k].sum()
        agg.append({"modelo": name, "gl_modelo": dof[name], "R2_ponderado_k_PCs_%": float((w_k * r2[name][:k]).sum() * 100),
                    "R2_varianza_total_%": float((ratio * r2[name]).sum() * 100), "R2_PC1_%": float(r2[name][0] * 100)})
    agg_table = pd.DataFrame(agg)
    agg_table["residuo_ponderado_k_PCs_%"] = 100 - agg_table["R2_ponderado_k_PCs_%"]
    agg_table["residuo_varianza_total_%"] = 100 - agg_table["R2_varianza_total_%"]
    save_table(agg_table, ctx, "pvca_efectos_fijos")
    # --- PVCA (LMM, REML): reproducción con la función del pipeline y versión con la matriz de R leída en su orden real ---
    n_lmm = min(len(ratio), max_pcs_lmm)
    t0 = time.perf_counter()
    fixed, status = r_lmm_variance_matrix(scores[:, :n_lmm], meta, TERMS)
    logger.info("lmer sobre %d PCs en %.0f s (%s)", n_lmm, time.perf_counter() - t0, {s: status.count(s) for s in set(status)})
    pipeline, _ = r_lmm_variance_components(scores[:, :k], meta, TERMS)             # exactamente como run_pvca
    ks = sorted({kk for kk in (k, 50, 100, 200, n_lmm) if kk <= n_lmm})
    ext = []
    for kk in ks:
        pct = pvca_aggregate(fixed, ratio, kk, TERMS)
        retained = float(ratio[:kk].sum())
        ext.append({"k_PCs": kk, "varianza_retenida_%": retained * 100, **{f"{t}_%": pct[t] for t in TERMS}, "Residual_%": pct["Residual"],
                    "Residual_sobre_varianza_total_%": pct["Residual"] * retained + (1 - retained) * 100})
    ext_table = pd.DataFrame(ext)
    save_table(ext_table, ctx, "pvca_extension_k")
    reproduced = pvca_aggregate(pipeline, ratio, k, TERMS)
    corrected = pvca_aggregate(fixed, ratio, k, TERMS)
    diff = max(abs(reproduced[t] - PUBLISHED[t]) for t in PUBLISHED)
    layout = pd.DataFrame({"PC": [1, 2, 3], **{f"{t} (R, correcto)": fixed[:3, i] for i, t in enumerate([*TERMS, "Residual"])},
                           **{f"{t} (pipeline)": pipeline[:3, i] for i, t in enumerate([*TERMS, "Residual"])}})
    layout["Var(PC) real"] = [float(scores[:, j].var()) for j in range(3)]
    layout["Suma componentes (R) / Var(PC)"] = fixed[:3].sum(axis=1) / layout["Var(PC) real"].to_numpy()
    save_table(layout, ctx, "pvca_diagnostico_layout")
    summary = pd.DataFrame({"factor": list(PUBLISHED), "publicado_%": list(PUBLISHED.values()), "reproducido_pipeline_%": [reproduced[f] for f in PUBLISHED],
                            "corregido_%": [corrected[f] for f in PUBLISHED]})
    save_table(summary, ctx, "pvca_publicado_vs_corregido")
    pc1_lmm = fixed[0] / fixed[0].sum() * 100
    text = _section(k, data.log_cpm.shape, ratio, per_pc, pc1, agg_table, ext_table, summary, diff, pc1_lmm, layout, status[:k])
    return {"markdown": text, "key": {"pc1_eta2": pc1["eta2"], "k": k, "residual_pvca_published": float(reproduced["Residual"]),
                                      "residual_pvca_corrected": float(corrected["Residual"])}}


def _section(k: int, shape: tuple[int, int], ratio: np.ndarray, per_pc: pd.DataFrame, pc1: dict[str, float], agg: pd.DataFrame, ext: pd.DataFrame,
             summary: pd.DataFrame, diff: float, pc1_lmm: np.ndarray, layout: pd.DataFrame, status: list[str]) -> str:
    """Redacta la sección Markdown de el experimento 1."""
    retained = ratio[:k].sum() * 100
    shown = per_pc[per_pc["PC"] <= 10].round(3)
    pc1_row = ", ".join(f"{t} {v:.2f} %" for t, v in zip([*TERMS, "Residual"], pc1_lmm))
    fit = dict(zip(*np.unique(status, return_counts=True)))
    return "\n".join([
        "## 1. Auditoría del 2,0 % residual del PVCA",
        "",
        "### 1.1 Cómo se agregó la varianza (`glioma/evaluation/pvca.py::run_pvca`)",
        "",
        f"Se hace PCA de la matriz Z-score y se retienen las `k` primeras PCs hasta acumular ≥ 70 % de varianza (**k = {k}**, varianza retenida "
        f"**{retained:.2f} %**). Por PC se ajusta `lmer(PC ~ 1 + (1|Clase) + (1|Centro) + (1|TSS), REML)`, las varianzas de cada PC se **renormalizan a "
        "fracciones que suman 1** (`variances / variances.sum(axis=1)`) y se promedian con pesos `ratio[:k] / ratio[:k].sum()`. "
        f"**Respuesta a la pregunta:** sí, es una renormalización sobre las primeras {k} PCs; la varianza de las PCs descartadas "
        f"({100 - retained:.2f} % del total) queda fuera de todos los denominadores, de modo que el 2,04 % NO es el residuo sobre la varianza total.",
        "",
        "### 1.2 Hallazgo adicional: la matriz de varianzas del `lmer` se reordena mal en `r_lmm_variance_components`",
        "",
        "`glioma_lmm_variance` (R) devuelve una matriz `n_PCs x (términos+1)` y `np.asarray` ya la entrega con esa forma; la línea "
        "`.reshape(len(terms)+1, n_PCs).T` de `glioma/utils/r_bridge.py::r_lmm_variance_components` la vuelve a interpretar y MEZCLA los componentes de "
        "varianza de distintas PCs. Comparación para PC1-PC3 (varianzas por término; `Var(PC) real` es la varianza muestral de la PC):",
        "",
        md_table(layout.round(2)),
        "",
        "Cautela adicional: Clase y Centro son efectos aleatorios de solo 3 niveles muy desbalanceados; su varianza REML (estimada como varianza no "
        "ponderada de 3 medias) puede superar la varianza real de la PC (columna `Suma componentes / Var(PC)` > 1), por lo que los porcentajes de "
        "un LMM así no equivalen a una fracción de varianza explicada. La alternativa interpretable es el η²/R² de efectos fijos de la sección 1.3-1.4.",
        "",
        f"La función del pipeline reproduce los valores publicados (diferencia máx. {diff:.1e} p.p.), es decir, las cifras 73,7/20,6/3,7/2,0 proceden de la "
        "matriz reordenada. Con la matriz leída en su orden real (`r_lmm_variance_matrix`, nueva función auxiliar; la original no se ha modificado), "
        f"el PVCA con las mismas {k} PCs es (ajustes `lmer`: {fit}):",
        "",
        md_table(summary.round(3)),
        "",
        f"Matriz: {shape[0]} pacientes × {shape[1]} genes (preprocesador congelado de 06a; log2 CPM-TMM, Z-score; PCA idéntica a la del EDA: varianza "
        "acumulada y k coinciden).",
        "",
        "### 1.3 ANOVA de un factor `PC ~ Clase_Molecular` (efectos fijos)",
        "",
        f"**PC1**: la clase molecular explica **{pc1['eta2'] * 100:.2f} %** de su varianza (η²) y el residuo individual (varianza intra-clase) es "
        f"**{pc1['residual'] * 100:.2f} %**; F({pc1['df1']}, {pc1['df2']}) = {pc1['F']:.1f}, p = {pc1['p']:.2e}. "
        f"Con el LMM (Clase+Centro+TSS) la PC1 se reparte así: {pc1_row}.",
        "",
        "Primeras 10 PCs (η² de Clase y residuo de un factor; R² de los modelos aditivos con Centro y TSS):",
        "",
        md_table(shown, 3),
        "",
        f"### 1.4 Efectos fijos agregados: sobre las {k} PCs retenidas (renormalizado) y sobre la varianza TOTAL",
        "",
        md_table(agg.round(3)),
        "",
        "### 1.5 Extensión del PVCA (LMM, matriz corregida) a más componentes",
        "",
        "`Residual_sobre_varianza_total_%` asigna al residuo toda la varianza de las PCs excluidas (cota superior del residuo no explicado por los tres "
        f"factores). La fila k = {k} es el PVCA corregido con el mismo criterio del 70 %.",
        "",
        md_table(ext.round(3)),
        "",
    ])
