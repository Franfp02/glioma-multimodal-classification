"""Análisis del torneo WSI-MIL: métricas Macro OvR por paciente, contrastes no paramétricos, tablas, figuras y registro de reproducibilidad.

Todas las métricas y curvas se calculan sobre las probabilidades AGREGADAS A NIVEL DE PACIENTE (media de las de sus
láminas) de cada partición de validación. El contraste de hipótesis principal es sobre el AUROC (``hypothesis_metric``) de los 4
agregadores en las 20 particiones (Friedman global + post-hoc Wilcoxon firmado pareado con FDR de Benjamini-Hochberg);
las demás métricas principales se contrastan igual como apoyo. El módulo calcula y registra estadísticos y valores p, y no
aplica ningún criterio para designar un agregador ganador. Se guardan además la eficiencia computacional (parámetros
entrenables, épocas, tiempo y picos de RAM y VRAM) y el registro de reproducibilidad ``<prefijo>_provenance.json``.

Aviso metodológico (como en el torneo RNA-Seq): las 20 particiones comparten pacientes (5 particiones x 4 repeticiones), así
que sus bloques no son independientes y los p-valores son orientativos (optimistas).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from glioma.evaluation.classification_metrics import macro_pr_curve, macro_ovr_metrics, macro_roc_curve
from glioma.evaluation.mil_plots import aggregator_boxplots
from glioma.evaluation.tournament_plots import roc_pr_panel
from glioma.evaluation.tournament_provenance import write_provenance
from glioma.evaluation.tournament_stats import compare_metrics, metric_tables, summarize_metrics
from glioma.models.mil_factory import DISPLAY_NAMES
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic

logger = logging.getLogger(__name__)
PREFIX = "wsi_tournament"


def load_results(out_dir: Path, n_partitions: int, aggregators: Sequence[str], classes: Sequence[str], grid: np.ndarray
                 ) -> dict[str, Any]:
    """Carga las predicciones por paciente de todas las particiones y calcula métricas y curvas ROC/PR.

    Raises:
        FileNotFoundError: Si falta cualquier resultado (el análisis exige las 20 particiones completas).
    """
    rows, curves, prob_rows, missing = [], {a: {"roc": [], "pr": []} for a in aggregators}, [], []
    for pid in range(n_partitions):
        for name in aggregators:
            path = out_dir / f"p{pid:02d}" / f"{name}.json"
            if not path.exists():
                missing.append(str(path))
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            y, proba = np.asarray(data["y_true"]), np.asarray(data["proba"])
            rows.append({"partition_id": pid, "aggregator": name, "n_test_patients": len(y), "n_test_slides": len(data["slides"]["slide_id"]),
                         "trainable_params": data["n_params"]["trainable_parameters"], "best_epoch": data["best_epoch"],
                         "stopped_epoch": data["stopped_epoch"], "best_val_auroc": data["best_val_auroc"],
                         "weighted_sampling": data["weighted_sampling"], "seconds": data["seconds"], "ram_peak_mb": data["ram_peak_mb"],
                         "vram_peak_mb": data["vram_peak_mb"], **macro_ovr_metrics(y, proba)})
            curves[name]["roc"].append(macro_roc_curve(y, proba, grid))
            curves[name]["pr"].append(macro_pr_curve(y, proba, grid))
            for patient, label, p in zip(data["patients"], y, proba):
                prob_rows.append({"partition_id": pid, "aggregator": name, "patient_id": patient, "y_true": int(label),
                                  **{f"p_{c}": float(v) for c, v in zip(classes, p)}})
    if missing:
        raise FileNotFoundError(f"Torneo WSI incompleto ({len(missing)} resultados ausentes), p. ej. {missing[:3]}")
    return {"metrics": pd.DataFrame(rows), "curves": curves, "patient_proba": pd.DataFrame(prob_rows)}


def efficiency_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Parámetros entrenables, épocas, tiempo y picos de RAM/VRAM medios por agregador (RAM incluye los workers)."""
    cols = ["trainable_params", "best_epoch", "stopped_epoch", "seconds", "ram_peak_mb", "vram_peak_mb"]
    out = metrics.groupby("aggregator")[cols].mean()
    out["trainable_params"] = out["trainable_params"].astype(int)
    out["total_hours"] = metrics.groupby("aggregator")["seconds"].sum() / 3600.0
    return out.reset_index()


PROVENANCE_SECTIONS: tuple[str, ...] = ("feature_extraction", "dataloader", "training", "evaluation", "aggregators", "mil_tournament")


def run_report(out_dir: Path, wsi_cfg: dict[str, Any], global_cfg: dict[str, Any], tables_dir: Path, plots_dir: Path,
               metrics_dir: Path, manifest: Optional[Mapping[str, Any]] = None, validation_splits: Optional[Path] = None
               ) -> dict[str, Any]:
    """Análisis completo del torneo, con escritura de tablas, figuras, resumen y registro de reproducibilidad.

    Args:
        out_dir: Directorio de *checkpoints* con las carpetas ``pXX``.
        wsi_cfg: Configuración de ``config_wsi.yaml``.
        global_cfg: Configuración de ``config_global.yaml``.
        tables_dir: Destino de las tablas.
        plots_dir: Destino de las figuras.
        metrics_dir: Destino del resumen y del registro de reproducibilidad.
        manifest: Manifiesto de particiones congeladas, que se incorpora al registro de reproducibilidad.
        validation_splits: Fichero congelado con las particiones de validación interna, cuya suma de verificación se registra.

    Returns:
        Resumen escrito en ``<prefijo>_summary.json``, sin designación de ganador.
    """
    tour, alpha = wsi_cfg["mil_tournament"], global_cfg["statistical_testing"]["alpha"]
    n_partitions, classes = global_cfg["reproducibility"]["n_tournament_partitions"], global_cfg["project"]["classes"]
    order = list(tour["aggregator_order"])
    grid = np.linspace(0.0, 1.0, tour["roc_pr_grid_points"])
    res = load_results(out_dir, n_partitions, order, classes, grid)
    metrics, primary = res["metrics"], tour["primary_metrics"]
    names = [*primary, *tour["secondary_metrics"]]
    friedman, post = compare_metrics(metric_tables(metrics, "aggregator", order, primary), alpha)
    tables = {"metrics_per_partition": metrics, "metrics_summary": summarize_metrics(metrics, ["aggregator"], names),
              "efficiency": efficiency_table(metrics), "patient_probabilities": res["patient_proba"],
              "friedman": friedman, "posthoc_wilcoxon_bh": post}
    table_paths = [write_csv_atomic(frame, tables_dir / f"{PREFIX}_{key}.csv") for key, frame in tables.items()]

    main_metric = tour["hypothesis_metric"]
    mean_main = metrics.groupby("aggregator")[main_metric].mean().reindex(order)
    paths = {"boxplots": aggregator_boxplots(metrics, order, DISPLAY_NAMES, n_partitions, plots_dir / f"{PREFIX}_boxplots")}
    panel = metrics.rename(columns={"aggregator": "classifier"})
    paths["roc_pr_panel"] = roc_pr_panel(res["curves"], panel, grid, grid, DISPLAY_NAMES,
                                         f"Torneo WSI-MIL: ROC y PR por paciente en las {n_partitions} particiones",
                                         plots_dir / f"{PREFIX}_roc_pr_panel")
    summary = {"hypothesis_metric": main_metric, "mean_by_aggregator": {a: float(v) for a, v in mean_main.items()},
               "friedman": friedman.set_index("metric")[["friedman_stat", "friedman_p"]].to_dict("index"),
               "alpha": alpha, "n_partitions": n_partitions, "tables": [p.name for p in table_paths],
               "plots": {k: [str(p) for p in v] for k, v in paths.items()}}
    summary_path = write_json_atomic(summary, metrics_dir / f"{PREFIX}_summary.json")
    produced = [*table_paths, *(p for v in paths.values() for p in v), summary_path]
    inputs = {"mil_validation_splits": validation_splits} if validation_splits else None
    write_provenance(metrics_dir / f"{PREFIX}_provenance.json", PREFIX, wsi_cfg, global_cfg, out_dir, produced,
                     Path(tables_dir).parent, manifest, PROVENANCE_SECTIONS, inputs)
    logger.info("Análisis del torneo WSI escrito (%d tablas, %d figuras); no se designa ningún ganador.", len(table_paths),
                sum(len(v) for v in paths.values()))
    return summary
