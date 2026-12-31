"""Interfaz ``rpy2`` con el R del entorno conda (edgeR, lme4, org.Hs.eg.db, limma, variancePartition, clusterProfiler).

Todas las llamadas a R del proyecto pasan por aquí para tener un único punto de inicialización:

* ``R_HOME`` se fija al R del entorno Conda activo (``<prefix>/lib/R``); sin esto, un ``/usr/bin/R`` del sistema puede
  sombrear al R del entorno cuando éste no está activado.
* Las funciones R se definen una sola vez (``_R_SOURCE``) y se invocan con matrices ``numpy`` convertidas a ``double``.
* Los mensajes de R se redirigen al ``logging`` (nivel DEBUG) para no ensuciar la salida estándar.
"""

from __future__ import annotations

import logging
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_R_SOURCE = r"""
suppressPackageStartupMessages(library(edgeR))

# Muestra de referencia de TMM. edgeR (>= 3.x) la elige dentro de calcNormFactors y NO la guarda en el objeto
# (y$samples solo tiene group/lib.size/norm.factors), asi que se replica aqui la regla de edgeR y se pasa de forma
# explicita via refColumn: cuantil 0.75 de las proporciones mas cercano a su media (o max sqrt-suma si degenerado).
glioma_tmm_reference <- function(x, lib_size) {
  x <- x[rowSums(x > 0) > 0, , drop = FALSE]
  f75 <- suppressWarnings(apply(x, 2, quantile, probs = 0.75)) / lib_size
  if (median(f75) < 1e-20) which.max(colSums(sqrt(x))) else which.min(abs(f75 - mean(f75)))
}

glioma_filter_tmm <- function(counts, group, min_count, min_total_count, large_n) {
  group <- factor(group)
  design <- model.matrix(~ 0 + group)
  y <- DGEList(counts = counts)
  keep <- filterByExpr(y, design = design, min.count = min_count,
                       min.total.count = min_total_count, large.n = large_n)
  y <- y[keep, , keep.lib.sizes = FALSE]
  ref <- glioma_tmm_reference(y$counts, y$samples$lib.size)
  y <- calcNormFactors(y, method = "TMM", refColumn = ref)
  # Seguridad: la referencia replicada debe dar exactamente los factores de edgeR con su seleccion interna.
  check <- calcNormFactors(y$counts, lib.size = y$samples$lib.size, method = "TMM")
  if (!isTRUE(all.equal(as.numeric(check), y$samples$norm.factors, tolerance = 1e-10)))
    stop("La referencia TMM replicada no coincide con la de edgeR: revisar glioma_tmm_reference")
  f <- y$samples$norm.factors
  # f = raw / exp(mean(log(raw))) y raw[ref] = 1  =>  raw = f / f[ref]; log_gm_raw = media(log(raw)) = -log(f[ref])
  list(keep = as.logical(keep), lib_size = y$samples$lib.size, norm_factors = f, ref_index = as.integer(ref),
       raw_factors = f / f[ref], log_gm_raw = -log(f[ref]))
}

# Proyecta TMM sobre muestras nuevas (test/validacion) con la referencia y la escala CONGELADAS en entrenamiento.
# Cada muestra se compara solo con la referencia: el factor es independiente del lote.
glioma_project_tmm <- function(counts, ref_counts, keep, log_gm_raw) {
  x <- counts[keep, , drop = FALSE]
  r <- ref_counts[keep]
  lib <- colSums(x)
  ref_lib <- sum(r)
  raw <- vapply(seq_len(ncol(x)), function(i) {
    f <- calcNormFactors(cbind(r, x[, i]), lib.size = c(ref_lib, lib[i]), method = "TMM", refColumn = 1)
    unname(f[2] / f[1])
  }, numeric(1))
  list(lib_size = lib, norm_factors = raw / exp(log_gm_raw))
}

glioma_lmm_variance <- function(pcs, meta, terms) {
  suppressPackageStartupMessages(library(lme4))
  rhs <- paste(sprintf("(1|%s)", terms), collapse = " + ")
  frm <- as.formula(paste("y ~ 1 +", rhs))
  ctrl <- lmerControl(check.conv.grad = "ignore", check.conv.singular = "ignore", check.nlev.gtr.1 = "ignore",
                      check.nobs.vs.nlev = "ignore", check.nobs.vs.nRE = "ignore", check.nobs.vs.rankZ = "ignore")
  out <- matrix(NA_real_, nrow = ncol(pcs), ncol = length(terms) + 1)
  status <- character(ncol(pcs))
  for (j in seq_len(ncol(pcs))) {
    d <- cbind(meta, y = pcs[, j])
    fit <- tryCatch(suppressMessages(suppressWarnings(lmer(frm, data = d, REML = TRUE, control = ctrl))),
                    error = function(e) NULL)
    if (is.null(fit)) { status[j] <- "error"; next }
    vc <- as.data.frame(VarCorr(fit))
    out[j, ] <- c(vapply(terms, function(t) sum(vc$vcov[vc$grp == t]), numeric(1)), sum(vc$vcov[vc$grp == "Residual"]))
    status[j] <- if (isSingular(fit)) "singular" else "ok"
  }
  list(variances = out, status = status)
}

glioma_orgdb_symbols <- function(ids) {
  suppressPackageStartupMessages({ library(AnnotationDbi); library(org.Hs.eg.db) })
  ids <- intersect(ids, keys(org.Hs.eg.db, keytype = "ENSEMBL"))
  if (length(ids) == 0) return(list(ensembl = character(0), symbol = character(0)))
  res <- suppressMessages(AnnotationDbi::select(org.Hs.eg.db, keys = ids, keytype = "ENSEMBL", columns = "SYMBOL"))
  res <- res[!is.na(res$SYMBOL), ]
  list(ensembl = as.character(res$ENSEMBL), symbol = as.character(res$SYMBOL))
}

glioma_orgdb_cytobands <- function(ids) {
  suppressPackageStartupMessages({ library(AnnotationDbi); library(org.Hs.eg.db) })
  ids <- intersect(ids, keys(org.Hs.eg.db, keytype = "ENSEMBL"))
  if (length(ids) == 0) return(list(ensembl = character(0), band = character(0)))
  res <- suppressMessages(AnnotationDbi::select(org.Hs.eg.db, keys = ids, keytype = "ENSEMBL", columns = "MAP"))
  res <- res[!is.na(res$MAP), ]
  list(ensembl = as.character(res$ENSEMBL), band = as.character(res$MAP))
}

glioma_official_symbols <- function() {
  suppressPackageStartupMessages(library(org.Hs.eg.db))
  unique(as.character(keys(org.Hs.eg.db, keytype = "SYMBOL")))
}

glioma_fisher <- function(tab, n_sim, seed, max_exact_cells) {
  exact <- if (length(tab) <= max_exact_cells) {
    tryCatch(list(p = fisher.test(tab, workspace = 2e8)$p.value, method = "exact"), error = function(e) NULL)
  } else NULL
  if (!is.null(exact)) return(exact)
  set.seed(seed)
  list(p = fisher.test(tab, simulate.p.value = TRUE, B = n_sim)$p.value, method = sprintf("montecarlo(B=%d)", n_sim))
}

# ---- Auditoria de ruido tecnico y biologia (script 08) -------------------------------------------------------------
# limma-trend sobre log2(CPM_TMM + 1): diseno ~ 0 + Clase + Centro (Centro con codificacion de tratamiento). Los contrastes de
# Clase (cada clase frente al resto) y de Centro (por pares) se estiman con la misma varianza a priori; los contrastes F (BH se aplica en
# Python sobre TODO el transcriptoma) usan contrastes independientes de rango completo.
glioma_limma_audit <- function(expr, clase, centro, class_levels, centre_levels, ref_centre, trend, robust) {
  suppressPackageStartupMessages(library(limma))
  clase <- factor(clase, levels = class_levels)
  centro <- relevel(factor(centro, levels = centre_levels), ref = ref_centre)
  design <- model.matrix(~ 0 + clase + centro)
  others <- setdiff(centre_levels, ref_centre)
  k <- length(class_levels)
  colnames(design) <- c(paste0("C_", class_levels), paste0("Z_", others))
  rank_design <- qr(design)$rank
  if (rank_design < ncol(design)) stop("Diseno limma de rango deficiente: Clase y Centro son colineales")
  fit <- lmFit(expr, design)
  weights <- function() setNames(numeric(ncol(design)), colnames(design))
  ovr <- vapply(class_levels, function(cl) {
    v <- weights(); v[paste0("C_", class_levels)] <- -1 / (k - 1); v[paste0("C_", cl)] <- 1; v
  }, numeric(ncol(design)))
  colnames(ovr) <- paste0(class_levels, "_vs_rest")
  pairs <- combn(centre_levels, 2)
  pair_cm <- vapply(seq_len(ncol(pairs)), function(j) {
    v <- weights(); a <- pairs[1, j]; b <- pairs[2, j]
    if (a != ref_centre) v[paste0("Z_", a)] <- v[paste0("Z_", a)] + 1
    if (b != ref_centre) v[paste0("Z_", b)] <- v[paste0("Z_", b)] - 1
    v
  }, numeric(ncol(design)))
  colnames(pair_cm) <- paste0(pairs[1, ], "_vs_", pairs[2, ])
  f_class <- vapply(class_levels[-1], function(cl) { v <- weights(); v[paste0("C_", cl)] <- 1; v[paste0("C_", class_levels[1])] <- -1; v },
                    numeric(ncol(design)))
  f_centre <- vapply(others, function(ce) { v <- weights(); v[paste0("Z_", ce)] <- 1; v }, numeric(ncol(design)))
  eb <- function(cm) eBayes(contrasts.fit(fit, cm), trend = trend, robust = robust)
  main <- eb(cbind(ovr, pair_cm)); fc <- eb(f_class); fz <- eb(f_centre)
  list(contrasts = colnames(main$coefficients), logFC = as.vector(main$coefficients), t = as.vector(main$t),
       p = as.vector(main$p.value), F_class = as.numeric(fc$F), p_F_class = as.numeric(fc$F.p.value),
       F_centre = as.numeric(fz$F), p_F_centre = as.numeric(fz$F.p.value), amean = as.numeric(fit$Amean),
       sigma = as.numeric(fit$sigma), df_prior = median(as.numeric(main$df.prior)), df_residual = as.numeric(fit$df.residual[1]),
       rank = rank_design, design_columns = colnames(design))
}

# variancePartition (REML): fracciones de varianza por gen que suman 1 (efectos aleatorios + residuo).
glioma_varpart <- function(expr, genes, samples, clase, centro, formula_txt) {
  suppressPackageStartupMessages({ library(variancePartition); library(BiocParallel) })
  rownames(expr) <- genes; colnames(expr) <- samples
  info <- data.frame(Clase_Molecular = factor(clase), Centro_Secuenciacion = factor(centro), row.names = samples)
  vp <- suppressWarnings(suppressMessages(fitExtractVarPartModel(expr, as.formula(formula_txt), info, REML = TRUE,
                                                                  BPPARAM = SerialParam(), showWarnings = FALSE)))
  list(genes = rownames(vp), terms = colnames(vp), values = as.vector(as.matrix(vp)))
}

# GSEA multiclase con clusterProfiler (fgsea multinivel). ``stats`` es el ranking S_g con nombres de gen (simbolos).
glioma_gsea <- function(stats, genes, term, member, min_size, max_size, n_perm, exponent, seed) {
  suppressPackageStartupMessages({ library(clusterProfiler); library(BiocParallel) })
  # fgsea paraleliza con fork por defecto: bloquea la sesion integrada de R en un proceso de Python con hilos. Ejecucion secuencial (determinista).
  BiocParallel::register(BiocParallel::SerialParam(), default = TRUE)
  ranking <- sort(setNames(as.numeric(stats), genes), decreasing = TRUE)
  set.seed(seed)
  res <- suppressWarnings(suppressMessages(GSEA(geneList = ranking, exponent = exponent, minGSSize = min_size, maxGSSize = max_size,
                                                eps = 0, pvalueCutoff = 1, pAdjustMethod = "BH", verbose = FALSE, seed = TRUE,
                                                by = "fgsea", nPermSimple = n_perm,
                                                TERM2GENE = data.frame(term = term, gene = member, stringsAsFactors = FALSE))))
  r <- as.data.frame(res@result)
  list(id = as.character(r$ID), size = as.integer(r$setSize), es = as.numeric(r$enrichmentScore), nes = as.numeric(r$NES),
       pvalue = as.numeric(r$pvalue), padj = as.numeric(r$p.adjust), core = as.character(r$core_enrichment))
}
"""


def _configure_r_home() -> None:
    """Apunta ``R_HOME`` al R del entorno conda activo (antes de importar ``rpy2``)."""
    candidate = Path(sys.prefix) / "lib" / "R"
    if (candidate / "bin" / "R").exists():
        os.environ["R_HOME"] = str(candidate)


@lru_cache(maxsize=1)
def get_r() -> Any:
    """Inicializa R una sola vez, define las funciones del proyecto y devuelve ``rpy2.robjects``.

    Returns:
        Módulo ``rpy2.robjects`` con las funciones ``glioma_*`` ya cargadas en el entorno global de R.
    """
    _configure_r_home()
    import rpy2.robjects as ro
    from rpy2.rinterface_lib import callbacks

    callbacks.consolewrite_print = lambda text: logger.debug("R: %s", text.rstrip())
    callbacks.consolewrite_warnerror = lambda text: logger.debug("R(warn): %s", text.rstrip())
    ro.r(_R_SOURCE)
    return ro


def _matrix(array: np.ndarray) -> Any:
    """Convierte un array 2D de numpy en una ``matrix`` de R (``double``, orden por columnas)."""
    ro = get_r()
    arr = np.asarray(array, dtype=np.float64)
    return ro.r.matrix(ro.FloatVector(arr.ravel(order="F")), nrow=arr.shape[0], ncol=arr.shape[1])


def r_versions() -> dict[str, str]:
    """Versiones de R y de los paquetes usados (se registran en el resumen del EDA)."""
    ro = get_r()
    pkgs = ("edgeR", "lme4", "org.Hs.eg.db", "limma", "variancePartition", "clusterProfiler", "fgsea", "DOSE")
    return {"R": str(ro.r("R.version.string")[0]), **{p: str(ro.r(f"as.character(packageVersion('{p}'))")[0]) for p in pkgs}}


def r_filter_by_expr_tmm(counts: np.ndarray, groups: Sequence[str], min_count: float, min_total_count: float,
                         large_n: int) -> dict[str, np.ndarray]:
    """``edgeR::filterByExpr`` (diseño por grupo) seguido de ``calcNormFactors(method='TMM')``.

    Args:
        counts: Matriz genes x muestras de conteos crudos.
        groups: Etiqueta de grupo (``Clase_Molecular``) por muestra (columna).
        min_count, min_total_count, large_n: Parámetros de ``filterByExpr``.

    Returns:
        ``keep`` (bool por gen), ``lib_size`` y ``norm_factors`` (por muestra, calculados con los genes retenidos) y el
        estado TMM a congelar para proyectar sobre test/CV: ``ref_index`` (columna de referencia, **0-based**, dentro de
        ``counts``), ``raw_factors`` (factor de cada muestra respecto a la referencia, antes de la media geométrica) y
        ``log_gm_raw`` (log de la media geométrica de entrenamiento). Para proyectar hace falta además el vector de
        conteos de la muestra de referencia (``counts[:, ref_index]``), no solo su índice.
    """
    ro = get_r()
    res = ro.r["glioma_filter_tmm"](_matrix(counts), ro.StrVector([str(g) for g in groups]), float(min_count),
                                    float(min_total_count), int(large_n))
    named = dict(zip(res.names, list(res)))
    return {"keep": _copy(named["keep"], dtype=bool), "lib_size": _copy(named["lib_size"], dtype=float),
            "norm_factors": _copy(named["norm_factors"], dtype=float), "ref_index": int(named["ref_index"][0]) - 1,
            "raw_factors": _copy(named["raw_factors"], dtype=float), "log_gm_raw": float(named["log_gm_raw"][0])}


def r_project_tmm(counts: np.ndarray, ref_counts: np.ndarray, keep: np.ndarray, log_gm_raw: float) -> dict[str, np.ndarray]:
    """Factores TMM de muestras nuevas (test/validación) con el estado congelado en entrenamiento.

    Cada muestra se normaliza únicamente frente a la muestra de referencia de entrenamiento y se reescala con la media
    geométrica de entrenamiento; no depende de las demás muestras proyectadas (ni de su número).

    Args:
        counts: Conteos crudos genes x muestras nuevas, con el MISMO orden/conjunto de genes que el entrenamiento.
        ref_counts: Conteos crudos (todos los genes) de la muestra de referencia de entrenamiento.
        keep: Máscara de genes ``filterByExpr`` ajustada en entrenamiento.
        log_gm_raw: ``log_gm_raw`` devuelto por :func:`r_filter_by_expr_tmm`.

    Returns:
        ``lib_size`` (suma de conteos de los genes retenidos) y ``norm_factors`` por muestra.
    """
    ro = get_r()
    res = ro.r["glioma_project_tmm"](_matrix(counts), ro.FloatVector(np.asarray(ref_counts, dtype=np.float64)),
                                     ro.BoolVector(np.asarray(keep, dtype=bool)), float(log_gm_raw))
    named = dict(zip(res.names, list(res)))
    return {"lib_size": _copy(named["lib_size"], dtype=float), "norm_factors": _copy(named["norm_factors"], dtype=float)}


def r_lmm_variance_components(pcs: np.ndarray, meta: pd.DataFrame, terms: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Ajusta, por componente, ``lmer(PC ~ 1 + (1|t1) + ... , REML=TRUE)`` y devuelve las varianzas.

    ``glioma_lmm_variance`` devuelve una matriz R de ``n_PCs x (len(terms) + 1)`` (almacenada por columnas). Se lee con
    ``as.vector`` (orden por columnas) y ``reshape(..., order="F")``, el mismo criterio que :func:`r_variance_partition` y
    :func:`r_limma_audit`. (Hasta la corrección del PVCA se aplicaba ``reshape(len(terms) + 1, n_PCs).T`` sobre una matriz que
    ``np.asarray`` ya entrega con su forma ``n_PCs x (len(terms) + 1)``, lo que mezclaba los componentes de varianza de PCs distintas.)

    Args:
        pcs: Matriz muestras x componentes.
        meta: Metadatos (una columna por factor simple usado en ``terms``).
        terms: Efectos aleatorios; ``"A:B"`` es la interacción.

    Returns:
        (matriz componentes x (len(terms)+1) con varianzas por término y del residuo, estado de ajuste por componente).
    """
    ro = get_r()
    factors = sorted({name for term in terms for name in term.split(":")})
    frame = ro.DataFrame({name: ro.FactorVector(ro.StrVector(meta[name].astype(str).tolist())) for name in factors})
    res = ro.r["glioma_lmm_variance"](_matrix(pcs), frame, ro.StrVector(list(terms)))
    named = dict(zip(res.names, list(res)))
    variances = _flat(ro, named["variances"]).reshape((pcs.shape[1], len(terms) + 1), order="F")
    return variances, [str(s) for s in named["status"]]


def r_lmm_variance_matrix(pcs: np.ndarray, meta: pd.DataFrame, terms: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Alias de :func:`r_lmm_variance_components` (se conserva por compatibilidad con el nombre anterior).

    Antes de la corrección del PVCA era la variante con la lectura correcta; ahora ambas funciones son idénticas.
    """
    return r_lmm_variance_components(pcs, meta, terms)


def r_orgdb_cytobands(ensembl_ids: Sequence[str]) -> pd.DataFrame:
    """Banda citogenética (``MAP`` de ``org.Hs.eg.db``, p. ej. ``1p36.33``) de cada ``ENSEMBL`` (puede haber relaciones 1:N)."""
    ro = get_r()
    res = ro.r["glioma_orgdb_cytobands"](ro.StrVector(list(ensembl_ids)))
    named = dict(zip(res.names, list(res)))
    return pd.DataFrame({"ensembl": [str(x) for x in named["ensembl"]], "band": [str(x) for x in named["band"]]})


def r_orgdb_symbols(ensembl_ids: Sequence[str]) -> pd.DataFrame:
    """Correspondencia entre ``ENSEMBL`` y ``SYMBOL`` de ``org.Hs.eg.db`` (símbolos oficiales; puede haber relaciones 1:N)."""
    ro = get_r()
    res = ro.r["glioma_orgdb_symbols"](ro.StrVector(list(ensembl_ids)))
    named = dict(zip(res.names, list(res)))
    return pd.DataFrame({"ensembl": [str(x) for x in named["ensembl"]], "symbol": [str(x) for x in named["symbol"]]})


def r_orgdb_official_symbols() -> set[str]:
    """Todos los símbolos oficiales (NCBI/HGNC) de ``org.Hs.eg.db``."""
    return {str(s) for s in get_r().r["glioma_official_symbols"]()}


def r_fisher_test(table: np.ndarray, n_simulations: int, seed: int, max_exact_cells: int = 10**9) -> tuple[float, str]:
    """Test de Fisher r x c: exacto si la tabla tiene <= ``max_exact_cells`` celdas y R lo permite; si no, Monte Carlo."""
    ro = get_r()
    res = ro.r["glioma_fisher"](_matrix(table), int(n_simulations), int(seed), int(max_exact_cells))
    named = dict(zip(res.names, list(res)))
    return float(named["p"][0]), str(named["method"][0])


def _copy(obj: Any, dtype: type = float) -> np.ndarray:
    """Copia a memoria de NumPy un vector de R (``np.asarray`` solo crea una vista del búfer de R, que el GC de R puede reutilizar)."""
    return np.array(obj, dtype=dtype, copy=True)


def _flat(ro: Any, obj: Any) -> np.ndarray:
    """Vector ``float`` plano (orden por columnas) de un objeto numérico de R, copiado a memoria propia."""
    return _copy(ro.r["as.vector"](obj))


def r_limma_audit(expr: pd.DataFrame, clase: Sequence[str], centro: Sequence[str], class_levels: Sequence[str],
                  centre_levels: Sequence[str], ref_centre: str, trend: bool = True, robust: bool = True) -> dict[str, Any]:
    """``limma`` (``lmFit`` + ``eBayes``) con diseño ``~ 0 + Clase + Centro`` sobre todo el transcriptoma.

    Args:
        expr: ``log2(CPM_TMM + 1)`` genes x pacientes (índice = ``gene_id``, columnas = pacientes).
        clase: ``Clase_Molecular`` de cada columna de ``expr``.
        centro: ``Centro_Secuenciacion`` de cada columna.
        class_levels: Orden de las clases (los contrastes son ``<clase>_vs_rest``).
        centre_levels: Centros (los contrastes por pares son ``<a>_vs_<b>`` en orden de niveles).
        ref_centre: Centro de referencia de la codificación de tratamiento (no cambia los contrastes).
        trend: ``eBayes(trend=TRUE)`` (limma-trend, entrada log-CPM).
        robust: ``eBayes(robust=TRUE)``.

    Returns:
        ``logfc``, ``t`` y ``p`` (DataFrames genes x contrastes), ``tests`` (``F_*`` y ``p_F_*`` de Clase y Centro por gen, sin ajustar),
        ``gene_stats`` (``amean``, ``sigma``) e ``info`` (rango del diseño, ``df_prior``, ``df_residual``, columnas del diseño).
    """
    ro = get_r()
    res = ro.r["glioma_limma_audit"](_matrix(expr.to_numpy()), ro.StrVector([str(c) for c in clase]), ro.StrVector([str(c) for c in centro]),
                                     ro.StrVector(list(class_levels)), ro.StrVector([str(c) for c in centre_levels]), str(ref_centre),
                                     bool(trend), bool(robust))
    named = dict(zip(res.names, list(res)))
    names, n = [str(c) for c in named["contrasts"]], expr.shape[0]
    shaped = {k: pd.DataFrame(_flat(ro, named[k]).reshape((n, len(names)), order="F"), index=expr.index, columns=names) for k in ("logFC", "t", "p")}
    tests = pd.DataFrame({k: _flat(ro, named[k]) for k in ("F_class", "p_F_class", "F_centre", "p_F_centre")}, index=expr.index)
    stats = pd.DataFrame({"amean": _flat(ro, named["amean"]), "sigma": _flat(ro, named["sigma"])}, index=expr.index)
    info = {"rank": int(named["rank"][0]), "df_prior": float(named["df_prior"][0]), "df_residual": float(named["df_residual"][0]),
            "design_columns": [str(c) for c in named["design_columns"]]}
    return {"logfc": shaped["logFC"], "t": shaped["t"], "p": shaped["p"], "tests": tests, "gene_stats": stats, "info": info}


def r_variance_partition(expr: pd.DataFrame, clase: Sequence[str], centro: Sequence[str],
                         formula: str = "~ (1|Clase_Molecular) + (1|Centro_Secuenciacion)") -> pd.DataFrame:
    """``variancePartition::fitExtractVarPartModel`` (REML) con efectos aleatorios de Clase y Centro.

    Args:
        expr: Expresión genes x pacientes (índice = identificador de gen).
        clase: ``Clase_Molecular`` por columna (en la fórmula, ``Clase_Molecular``).
        centro: ``Centro_Secuenciacion`` por columna.
        formula: Fórmula de efectos aleatorios con las variables ``Clase_Molecular`` y ``Centro_Secuenciacion``.

    Returns:
        DataFrame genes x (``Clase_Molecular``, ``Centro_Secuenciacion``, ``Residuals``) con fracciones de varianza (suman 1 por gen).
    """
    ro = get_r()
    res = ro.r["glioma_varpart"](_matrix(expr.to_numpy()), ro.StrVector([str(g) for g in expr.index]), ro.StrVector([str(s) for s in expr.columns]),
                                 ro.StrVector([str(c) for c in clase]), ro.StrVector([str(c) for c in centro]), str(formula))
    named = dict(zip(res.names, list(res)))
    genes, terms = [str(g) for g in named["genes"]], [str(t) for t in named["terms"]]
    values = _flat(ro, named["values"]).reshape((len(genes), len(terms)), order="F")
    return pd.DataFrame(values, index=genes, columns=terms).reindex(expr.index.astype(str))


def r_gsea(ranking: pd.Series, term2gene: pd.DataFrame, min_size: int, max_size: int, n_perm: int, seed: int,
           exponent: float = 1.0) -> pd.DataFrame:
    """``clusterProfiler::GSEA`` (fgsea multinivel, ajuste BH) con conjuntos de genes propios.

    Args:
        ranking: Estadístico ``S_g`` indexado por símbolo de gen (sin duplicados).
        term2gene: Columnas ``term`` y ``gene`` (símbolos), una fila por pertenencia.
        min_size, max_size: Tamaño mínimo y máximo de los conjuntos (tras intersectar con el ranking).
        n_perm: ``nPermSimple`` de fgsea.
        seed: Semilla de R.
        exponent: Exponente del peso del estadístico (1 = GSEA clásico).

    Returns:
        DataFrame con ``term``, ``set_size``, ``es``, ``nes``, ``pvalue``, ``p_adjust`` y ``core_enrichment`` (genes del conjunto *leading edge*, separados por ``/``).
    """
    ro = get_r()
    res = ro.r["glioma_gsea"](ro.FloatVector(ranking.to_numpy(dtype=float)), ro.StrVector([str(g) for g in ranking.index]),
                              ro.StrVector(term2gene["term"].astype(str).tolist()), ro.StrVector(term2gene["gene"].astype(str).tolist()),
                              int(min_size), int(max_size), int(n_perm), float(exponent), int(seed))
    named = dict(zip(res.names, list(res)))
    return pd.DataFrame({"term": [str(x) for x in named["id"]], "set_size": [int(x) for x in named["size"]],
                         "es": _copy(named["es"], dtype=float), "nes": _copy(named["nes"], dtype=float),
                         "pvalue": _copy(named["pvalue"], dtype=float), "p_adjust": _copy(named["padj"], dtype=float),
                         "core_enrichment": [str(x) for x in named["core"]]})
