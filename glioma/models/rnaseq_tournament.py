"""Ejecución de una partición del torneo RNA-Seq: preprocesamiento contra *data leakage*, 2 Stabl (6 modelos) y 6 modelos de sub-panel.

Por partición se ajustan, siempre con la partición de entrenamiento y evaluando en la partición de validación:

* 2 variantes de Stabl (Lasso, Adaptive Lasso) con las mismas variables artificiales (tipo según ``stabl.common_params.artificial_type``), que producen la firma ``S`` y el umbral ``theta``;
* sobre cada firma, 3 clasificadores (Reg. Logística L2, SVM lineal/RBF, XGBoost) con CV interna de 5 particiones (6 modelos);
* sobre los dos sub-paneles de la literatura (sin selección), los mismos 3 clasificadores (6 modelos).

Cada resultado se guarda en ``<out_dir>/pXX/`` (JSON atómico) y la partición es reanudable: lo ya calculado se omite.
El análisis en dos fases (variantes de Stabl y después clasificadores) se realiza a posteriori sobre los resultados completos.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from glioma.data.partitions import partition_members
from glioma.data.rnaseq_fold import FoldData, TournamentData, prepare_fold
from glioma.models.rna_classifiers import CLASSIFIERS, fit_predict_proba, prior_probabilities, selected_columns
from glioma.models.stabl_variants import VARIANTS, fit_stabl
from glioma.utils.atomic_io import write_json_atomic

logger = logging.getLogger(__name__)
os.environ.setdefault("PYTHONWARNINGS", "ignore")  # silencia ConvergenceWarning en los procesos de joblib (heredan el entorno)


@dataclass
class TournamentContext:
    """Datos, configuración y rutas compartidos por todas las particiones."""

    data: TournamentData
    manifest: dict[str, Any]
    classes: list[str]
    cfg: dict[str, Any]                      # config_rnaseq.yaml completo
    out_dir: Path
    panels: dict[str, list[str]] = field(default_factory=dict)     # {"panel_1_minimal": [símbolos], ...}
    stabl_n_jobs: Optional[int] = None


def stabl_group(variant: str) -> str:
    """Identificador del grupo de modelos de una variante de Stabl."""
    return f"stabl_{variant}"


def result_path(ctx: TournamentContext, pid: int, group: str, clf: str) -> Path:
    """Ruta del JSON de un modelo (grupo x clasificador) en la partición ``pid``."""
    return ctx.out_dir / f"p{pid:02d}" / f"{group}__{clf}.json"


def stabl_path(ctx: TournamentContext, pid: int, variant: str) -> Path:
    """Ruta del JSON con la firma de Stabl de una variante."""
    return ctx.out_dir / f"p{pid:02d}" / f"stabl_{variant}.json"


def _pending(ctx: TournamentContext, pid: int) -> bool:
    """¿Falta algún artefacto de la partición?"""
    needed = [stabl_path(ctx, pid, v) for v in VARIANTS]
    needed += [result_path(ctx, pid, stabl_group(v), c) for v in VARIANTS for c in CLASSIFIERS]
    needed += [result_path(ctx, pid, p, c) for p in ctx.panels for c in CLASSIFIERS]
    return not all(p.exists() for p in needed)


def _run_models(ctx: TournamentContext, pid: int, group: str, fold: FoldData, columns: np.ndarray, seed: int,
                extra: dict[str, Any]) -> None:
    """Entrena y evalúa los 3 clasificadores de un grupo de variables (firma de Stabl o sub-panel)."""
    clf_cfg, tour = ctx.cfg["classifiers"], ctx.cfg["rnaseq_tournament"]
    n_classes = len(ctx.classes)
    for clf in CLASSIFIERS:
        path = result_path(ctx, pid, group, clf)
        if path.exists():
            continue
        t0 = time.perf_counter()
        empty = len(columns) == 0
        if empty and tour["empty_signature_policy"] == "prior":
            proba = prior_probabilities(fold.y_train, len(fold.y_test), n_classes)
            out_params, cv_score = {}, float("nan")
        elif empty:
            raise ValueError("empty_signature_policy desconocida")
        else:
            res = fit_predict_proba(clf, selected_columns(fold.x_train, columns), fold.y_train,
                                    selected_columns(fold.x_test, columns), clf_cfg, n_classes, seed, tour["grid_n_jobs"])
            proba, out_params, cv_score = res.proba, res.best_params, res.cv_score
        write_json_atomic({"partition_id": pid, "group": group, "classifier": clf, "patients": fold.test_patients,
                           "y_true": fold.y_test, "proba": proba, "best_params": out_params, "cv_score": cv_score,
                           "n_features": int(len(columns)), "empty_signature": empty,
                           "seconds": time.perf_counter() - t0, **extra}, path)
        logger.info("[p%02d] %s | %s: %d genes, %.1f s", pid, group, clf, len(columns), time.perf_counter() - t0)


def run_partition(ctx: TournamentContext, pid: int) -> bool:
    """Ejecuta (o completa) la partición ``pid``; devuelve ``False`` si ya estaba terminada."""
    if not _pending(ctx, pid):
        logger.info("[p%02d] ya completa: se omite", pid)
        return False
    part = ctx.manifest["partitions"][pid]
    train, test = partition_members(ctx.manifest, pid, ctx.data.counts.columns)
    t0 = time.perf_counter()
    fold = prepare_fold(ctx.data, train, test, ctx.classes, ctx.cfg["preprocessing"])
    write_json_atomic({**fold.info, "partition_id": pid, "repeat": part["repeat"], "fold": part["fold"], "seed": part["seed"],
                       "seconds_preprocessing": time.perf_counter() - t0}, ctx.out_dir / f"p{pid:02d}" / "fold_info.json")
    logger.info("[p%02d] preprocesamiento: %d -> %d genes, referencia TMM %s", pid, fold.info["n_genes_input"],
                fold.info["n_genes_kept"], fold.info["tmm_ref_sample"])
    symbols = ctx.data.symbols.reindex(fold.gene_ids).to_numpy()
    cache: dict = {}
    for variant in VARIANTS:                                    # Fase 1: firmas de Stabl (variables artificiales compartidas)
        path = stabl_path(ctx, pid, variant)
        if path.exists():
            selected = np.flatnonzero(np.isin(fold.gene_ids, json.loads(path.read_text())["gene_ids"]))
        else:
            res = fit_stabl(variant, fold.x_train, fold.y_train, ctx.cfg["stabl"], cache, ctx.stabl_n_jobs)
            selected = res.selected
            write_json_atomic({"partition_id": pid, "variant": variant, "n_selected": res.n_selected, "theta": res.theta,
                               "min_fdp_plus": res.min_fdp_plus, "n_lambda_points": res.n_lambda_points,
                               "seconds": res.seconds, "gene_ids": fold.gene_ids[selected].tolist(),
                               "symbols": [str(s) for s in symbols[selected]]}, path)
        _run_models(ctx, pid, stabl_group(variant), fold, selected, part["seed"], {"variant": variant})
    for panel, genes in ctx.panels.items():                     # Torneo paralelo: sub-paneles de la literatura
        mask = np.isin(symbols, genes)
        missing = sorted(set(genes) - set(symbols[mask]))
        if missing:
            logger.warning("[p%02d] %s: genes ausentes tras filterByExpr: %s", pid, panel, missing)
        _run_models(ctx, pid, panel, fold, np.flatnonzero(mask), part["seed"], {"missing_genes": missing})
    logger.info("[p%02d] completada en %.1f min", pid, (time.perf_counter() - t0) / 60)
    return True
