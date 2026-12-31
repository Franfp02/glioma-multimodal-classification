"""Agregación del torneo transcriptómico, con tablas, contrastes, estabilidad de Nogueira, figuras y registro de trazabilidad.

El módulo lee los JSON por partición escritos por :mod:`glioma.models.rnaseq_tournament` (probabilidades de la partición de validación),
calcula las métricas macro-OvR y produce los siguientes artefactos.

* Métricas por partición y resumen, diagnósticos de Stabl, preprocesamiento de cada partición y frecuencia de las firmas.
* Fase 1: esparsidez, estabilidad de Jaccard y AUROC de referencia por variante, con sus contrastes.
* Fase 2: contrastes entre clasificadores dentro de cada grupo de variables (firmas de Stabl y subpaneles).
* Estabilidad insesgada de Nogueira y contraste entre variantes de Stabl, con su sensibilidad al universo génico.
* Figuras ROC y PR de las particiones, resumen JSON y registro de reproducibilidad (``<prefix>_provenance.json``).

El análisis no designa ningún modelo ganador. Cada tabla recoge estadísticos y p-valores para que la selección se razone
fuera del *script* con el conjunto completo de evidencias.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from glioma.evaluation.classification_metrics import METRIC_NAMES, macro_ovr_metrics, macro_pr_curve, macro_roc_curve
from glioma.evaluation.nogueira_report import analyze_stability, write_stability_outputs
from glioma.evaluation.tournament_phases import phase1_comparison, phase1_tables, phase2_comparison
from glioma.evaluation.tournament_plots import STABL_LABELS, roc_pr_panel, stabl_boxplots
from glioma.evaluation.tournament_provenance import write_provenance
from glioma.evaluation.tournament_stats import summarize_metrics
from glioma.models.rna_classifiers import CLASSIFIERS, DISPLAY_NAMES
from glioma.models.stabl_variants import VARIANTS
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic

logger = logging.getLogger(__name__)
PREFIX = "rnaseq_tournament"
STABL_DIAGNOSTIC_FIELDS: tuple[str, ...] = ("partition_id", "variant", "n_selected", "theta", "min_fdp_plus", "n_lambda_points", "seconds")


def load_results(out_dir: Path, n_partitions: int, groups: Sequence[str], grid: np.ndarray) -> dict[str, Any]:
    """Carga las predicciones de todas las particiones y calcula las métricas y las curvas ROC y PR sobre la malla ``grid``.

    Returns:
        Diccionario con las métricas por partición, las curvas por grupo y clasificador, los diagnósticos de Stabl, las
        firmas por variante y el preprocesamiento de cada partición.

    Raises:
        FileNotFoundError: Si falta algún artefacto, ya que el análisis exige las particiones completas.
    """
    rows, curves, stabl_rows, signatures, folds, missing = [], {}, [], {v: [] for v in VARIANTS}, [], []
    for pid in range(n_partitions):
        folder = out_dir / f"p{pid:02d}"
        for group in groups:
            for clf in CLASSIFIERS:
                path = folder / f"{group}__{clf}.json"
                if not path.exists():
                    missing.append(str(path))
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                y, proba = np.asarray(payload["y_true"]), np.asarray(payload["proba"])
                rows.append({"partition_id": pid, "group": group, "classifier": clf, "n_features": payload["n_features"],
                             "empty_signature": payload["empty_signature"], "seconds": payload["seconds"],
                             **macro_ovr_metrics(y, proba)})
                store = curves.setdefault((group, clf), {"roc": [], "pr": []})
                store["roc"].append(macro_roc_curve(y, proba, grid))
                store["pr"].append(macro_pr_curve(y, proba, grid))
        for variant in VARIANTS:
            path = folder / f"stabl_{variant}.json"
            if not path.exists():
                missing.append(str(path))
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            signatures[variant].append(set(payload["gene_ids"]))
            stabl_rows.append({k: payload[k] for k in STABL_DIAGNOSTIC_FIELDS})
        info = folder / "fold_info.json"
        if info.exists():
            folds.append(json.loads(info.read_text(encoding="utf-8")))
    if missing:
        raise FileNotFoundError(f"Torneo incompleto ({len(missing)} artefactos ausentes), p. ej. {missing[:3]}")
    return {"metrics": pd.DataFrame(rows), "curves": curves, "stabl": pd.DataFrame(stabl_rows), "signatures": signatures,
            "folds": pd.DataFrame(folds)}


def signature_frequency(signatures: Mapping[str, Sequence[set]], symbols: pd.Series) -> pd.DataFrame:
    """Número y frecuencia de particiones en las que cada gen forma parte de la firma de cada variante."""
    frames = []
    for variant, sets in signatures.items():
        counts = pd.Series([g for s in sets for g in s]).value_counts()
        frames.append(pd.DataFrame({"variant": variant, "gene_id": counts.index,
                                    "gene_symbol": symbols.reindex(counts.index).to_numpy(),
                                    "n_partitions": counts.to_numpy(), "frequency": counts.to_numpy() / len(sets)}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _write_tables(tables_dir: Path, prefix: str, named: Mapping[str, pd.DataFrame]) -> list[Path]:
    """Escribe cada tabla como ``<prefix>_<nombre>.csv`` y devuelve las rutas."""
    return [write_csv_atomic(frame, tables_dir / f"{prefix}_{name}.csv") for name, frame in named.items()]


def _phase1(res: Mapping[str, Any], tour: Mapping[str, Any], alpha: float) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Tablas y contrastes de la Fase 1; devuelve los valores por partición (para la figura) y las tablas a guardar."""
    metrics, base = res["metrics"], tour["baseline_classifier"]
    auroc = {v: metrics[(metrics["group"] == f"stabl_{v}") & (metrics["classifier"] == base)]
             .sort_values("partition_id")["auroc"].to_numpy() for v in VARIANTS}
    values = phase1_tables(res["signatures"], auroc)
    summary, post = phase1_comparison(values, tour["phase1"]["directions"], alpha)
    long = pd.concat(values, names=["metric", "partition_id"]).reset_index()
    return values, {"phase1_values": long, "phase1_friedman": summary, "phase1_posthoc_wilcoxon_bh": post}


def _nogueira(res: Mapping[str, Any], alpha: float, d: Optional[int], tables_dir: Path, plots_dir: Path, prefix: str
              ) -> tuple[dict[str, Any], list[Path], list[Path]]:
    """Estabilidad de Nogueira. Si no está definida (firmas degeneradas) se registra el motivo en lugar de interrumpir el análisis."""
    folds = res["folds"]
    try:
        result = analyze_stability(res["signatures"], folds["n_genes_kept"].tolist(), folds["n_genes_input"].tolist(), alpha, d)
    except ValueError as exc:
        logger.warning("Estabilidad de Nogueira no definida: %s", exc)
        return {"status": "not_defined", "reason": str(exc)}, [], []
    tables, figures = write_stability_outputs(result, tables_dir, plots_dir, prefix)
    summary = {"status": "computed", "d_main": result["d_main"], "d_options": result["d_options"], "alpha": alpha,
               "stability": result["stability"].to_dict("records"), "test": result["test"],
               "caveat": "Las particiones se solapan y comparten las variables artificiales entre variantes, por lo que los "
                         "valores p son orientativos."}
    return summary, tables, figures


def run_report(out_dir: Path, cfg: dict[str, Any], global_cfg: dict[str, Any], tables_dir: Path, plots_dir: Path,
               metrics_dir: Path, symbols: pd.Series, panels: dict[str, list[str]], prefix: str = PREFIX,
               manifest: Optional[Mapping[str, Any]] = None, nogueira_d: Optional[int] = None) -> dict[str, Any]:
    """Análisis completo del torneo, con escritura de tablas, figuras, resumen y registro de reproducibilidad.

    Args:
        out_dir: Directorio de *checkpoints* con las carpetas ``pXX``.
        cfg: Configuración de ``config_rnaseq.yaml``.
        global_cfg: Configuración de ``config_global.yaml``.
        tables_dir: Destino de las tablas.
        plots_dir: Destino de las figuras.
        metrics_dir: Destino del resumen y del registro de reproducibilidad.
        symbols: Símbolo HGNC indexado por identificador de gen.
        panels: Genes de los subpaneles de la literatura.
        prefix: Prefijo de todas las salidas. Los torneos con otro tipo de variable artificial lo modifican (por ejemplo
            ``rnaseq_tournament_knockoff``) para no sobrescribir los resultados de las permutaciones.
        manifest: Manifiesto de particiones congeladas, que se incorpora al registro de reproducibilidad.
        nogueira_d: Universo génico común de la estabilidad de Nogueira. Por defecto, la mediana de genes retenidos.

    Returns:
        Resumen escrito en ``<prefix>_summary.json``.
    """
    tour, alpha = cfg["rnaseq_tournament"], global_cfg["statistical_testing"]["alpha"]
    n_partitions = global_cfg["reproducibility"]["n_tournament_partitions"]
    grid = np.linspace(0.0, 1.0, tour["roc_pr_grid_points"])
    groups = [*[f"stabl_{v}" for v in VARIANTS], *panels]
    res = load_results(out_dir, n_partitions, groups, grid)
    metrics = res["metrics"]
    names = [*tour["primary_metrics"], *tour["secondary_metrics"]]

    phase1_values, phase1_tables_out = _phase1(res, tour, alpha)
    phase2_summary, phase2_post = phase2_comparison(metrics, groups, CLASSIFIERS, names, alpha)
    outputs = _write_tables(tables_dir, prefix, {
        "metrics_per_partition": metrics, "metrics_summary": summarize_metrics(metrics, ["group", "classifier"], METRIC_NAMES),
        "stabl_diagnostics": res["stabl"], "fold_preprocessing": res["folds"],
        "signature_frequency": signature_frequency(res["signatures"], symbols), **phase1_tables_out,
        "phase2_friedman": phase2_summary, "phase2_posthoc_wilcoxon_bh": phase2_post})
    nogueira, nogueira_tables, nogueira_figures = _nogueira(res, alpha, nogueira_d, tables_dir, plots_dir, prefix)

    figures = {"stabl_panel": stabl_boxplots(phase1_values, plots_dir / f"{prefix}_stabl_panel")}
    for group in groups:
        key = group.removeprefix("stabl_")
        label = STABL_LABELS.get(key, f"{group} ({len(panels[group])} genes)" if group in panels else group)
        figures[f"roc_pr_{key}"] = roc_pr_panel(
            {c: res["curves"][(group, c)] for c in CLASSIFIERS}, metrics[metrics["group"] == group], grid, grid, DISPLAY_NAMES,
            f"{label}: curvas ROC y PR de las {n_partitions} particiones", plots_dir / f"{prefix}_roc_pr_{key}")
    if nogueira_figures:
        figures["nogueira_stability"] = nogueira_figures

    summary = {"n_partitions": n_partitions, "artificial_type": cfg["stabl"]["common_params"]["artificial_type"], "alpha": alpha,
               "tables": [p.name for p in [*outputs, *nogueira_tables]], "nogueira": nogueira,
               "figures": {k: [p.name for p in v] for k, v in figures.items()},
               "empty_signatures": int(metrics["empty_signature"].sum())}
    summary_path = write_json_atomic(summary, metrics_dir / f"{prefix}_summary.json")
    produced = [*outputs, *nogueira_tables, *(p for v in figures.values() for p in v), summary_path]
    write_provenance(metrics_dir / f"{prefix}_provenance.json", prefix, cfg, global_cfg, out_dir, produced,
                     Path(tables_dir).parent, manifest)
    logger.info("Análisis del torneo '%s' escrito (%d tablas, %d figuras); no se designa ningún ganador.", prefix,
                len(outputs) + len(nogueira_tables), sum(len(v) for v in figures.values()))
    return summary
