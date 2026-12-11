"""Informes del pipeline WSI: K_n por lámina, láminas fallidas, resumen global y figura de QC (mini-EDA).

Todas las tablas se derivan del estado persistente (:class:`glioma.data.wsi_state.PipelineState`) y de los CSV de QC, de
modo que se pueden regenerar en cualquier momento sin tocar datos.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Optional  # noqa: E402

from glioma.data.wsi_state import STAGES, PipelineState, stage_index  # noqa: E402
from glioma.evaluation.figure_io import OKABE_ITO, save_figure  # noqa: E402

COUNT_COLUMNS: tuple[str, ...] = ("batch", "patient_id", "file_id", "slide_id", "n_patches", "stage", "attempts")
FAILED_COLUMNS: tuple[str, ...] = ("batch", "patient_id", "file_id", "slide_id", "failed_stage", "error", "attempts",
                                   "timestamp")
BLUE, ORANGE = OKABE_ITO["blue"], OKABE_ITO["orange"]


def patch_counts_frame(state: PipelineState) -> pd.DataFrame:
    """Tabla K_n: una fila por lámina con el nº de parches de tejido y la etapa alcanzada."""
    rows = [{"batch": b.name, "patient_id": s.patient_id, "file_id": s.file_id, "slide_id": s.slide_id,
             "n_patches": s.n_patches, "stage": s.stage, "attempts": s.attempts}
            for b in state.batches.values() for s in b.slides.values()]
    return pd.DataFrame(rows, columns=list(COUNT_COLUMNS)).sort_values(["batch", "patient_id", "file_id"]).reset_index(drop=True)


def failed_frame(state: PipelineState) -> pd.DataFrame:
    """Informe de errores: láminas con fallo vigente (etapa, mensaje, intentos acumulados)."""
    rows = [{"batch": b.name, "patient_id": s.patient_id, "file_id": s.file_id, "slide_id": s.slide_id,
             "failed_stage": s.failure["stage"], "error": s.failure["error"], "attempts": s.attempts,
             "timestamp": s.failure["timestamp"]} for b in state.batches.values() for s in b.failed]
    return pd.DataFrame(rows, columns=list(FAILED_COLUMNS)).sort_values(["batch", "patient_id", "file_id"]).reset_index(drop=True)


def summarize_state(state: PipelineState) -> dict[str, Any]:
    """Resumen global: láminas por etapa, fallidas, estado de cada lote y pacientes sin ninguna lámina procesada.

    ``patients_without_features`` son pacientes que quedarían fuera de la cohorte multimodal si el fallo persiste.
    """
    slides = [s for b in state.batches.values() for s in b.slides.values()]
    reached = {}
    for s in slides:
        reached.setdefault(s.patient_id, []).append(stage_index(s.stage) >= stage_index("PROCESSED"))
    return {"n_batches": len(state.batches), "n_slides": len(slides),
            "slides_by_stage": {st: sum(s.stage == st for s in slides) for st in STAGES},
            "n_failed": sum(bool(s.failure) for s in slides),
            "batches": {n: {"stage": b.stage, "n_slides": len(b.slides), "n_failed": len(b.failed),
                            "timings_s": {k: round(v, 1) for k, v in b.timings.items()}}
                        for n, b in sorted(state.batches.items())},
            "patients_without_features": sorted(p for p, ok in reached.items() if not any(ok))}


def plot_wsi_qc_summary(qc: pd.DataFrame, counts: Optional[pd.DataFrame], plots_dir: Path, stem: str) -> list[Path]:
    """Mini-EDA (2x2): MPP nativo, peso en MB, dimensiones del nivel 0 y K_n (parches por lámina)."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    readable = qc["readable"].fillna(False).astype(bool)
    ok = qc[readable]
    axes[0, 0].hist(ok["mpp_x"].dropna(), bins=30, color=BLUE)
    axes[0, 0].axvline(0.5, color=ORANGE, ls="--", label="Objetivo 20x (0.5 µm/px)")
    axes[0, 0].set(xlabel="MPP nativo (µm/px)", ylabel="Nº de láminas", title="Resolución nativa")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].hist(ok["size_mb"].dropna(), bins=30, color=BLUE)
    axes[0, 1].set(xlabel="Tamaño del archivo (MB)", ylabel="Nº de láminas", title="Peso de las láminas")
    axes[1, 0].scatter(ok["width"] / 1e3, ok["height"] / 1e3, s=10, alpha=0.5, color=BLUE)
    axes[1, 0].set(xlabel="Ancho nivel 0 (kpx)", ylabel="Alto nivel 0 (kpx)", title="Dimensiones")
    kn = counts["n_patches"].dropna() if counts is not None else pd.Series(dtype=float)
    if len(kn):
        axes[1, 1].hist(kn, bins=30, color=ORANGE)
        axes[1, 1].axvline(float(np.median(kn)), color="k", ls=":", label=f"Mediana = {np.median(kn):.0f}")
        axes[1, 1].legend(frameon=False)
    axes[1, 1].set(xlabel=r"$K_n$: parches por lámina (224 px, 20x)", ylabel="Nº de láminas",
                   title="Parches de tejido (Trident/HEST)")
    n_bad = int((~readable).sum())
    fig.suptitle(f"QC histopatológico de las WSI (n = {len(qc)} láminas; {n_bad} ilegibles)")
    return save_figure(fig, plots_dir / stem)
