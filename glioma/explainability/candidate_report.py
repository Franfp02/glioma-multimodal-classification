"""Salidas de la selección de candidatos (09f): tabla resumen, informe JSON con Top-N y alternativas, resumen de consola y comandos listos para ejecutar.

* ``selected_candidates.csv``: una fila por categoría de caso (7 filas; ``NOT_FOUND`` con campos vacíos y el diagnóstico en ``notes``).
* ``selected_candidates_report.json``: ganadores, Top-N de cada categoría (exactos primero, luego relajados), láminas de cada paciente con sus probabilidades,
  diagnóstico de condiciones y lista explícita de categorías sin coincidencia exacta.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import pandas as pd

from glioma.explainability.candidate_selection import EXACT, NOT_FOUND, ArchetypeResult, Candidate

CSV_COLUMNS: tuple[str, ...] = ("group", "archetype", "status", "patient_id", "slide_id", "slide_type", "patch_count", "true_class", "pred_rna", "prob_rna_true",
                                "pred_wsi", "prob_wsi_pred", "prob_wsi_true", "slide_pred_class", "slide_prob_pred", "slide_prob_true", "pred_mm",
                                "prob_mm_true", "evidence_vector_rna", "evidence_vector_wsi", "notes")


def _clean(value: Any) -> Any:
    """Escalares de NumPy a Python y ``NaN`` a ``None`` (JSON válido)."""
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and math.isnan(value) else value


def candidate_row(result: ArchetypeResult, candidate: Candidate | None) -> dict[str, Any]:
    """Fila del CSV de una categoría y su candidato (``None`` -> ``NOT_FOUND``)."""
    base = {"group": result.archetype.group, "archetype": f"{result.archetype.key}_{result.archetype.label}"}
    if candidate is None:
        last = result.diagnostics.get("relaxed", {}).get("conditions", [])
        return {**{c: None for c in CSV_COLUMNS}, **base, "status": NOT_FOUND, "notes": f"ninguna coincidencia ni con umbrales relajados; supervivientes por condición (relajado): {last}"}
    p, s = candidate.patient, candidate.slide
    notes = [f"lámina: {candidate.slide_reason}"]
    notes += [f"relajado: no cumple {candidate.unmet}"] if candidate.unmet else []
    notes += ["paciente repetido (sin alternativa del mismo nivel)"] if candidate.patient_reused else []
    values = {"status": candidate.status, "patient_id": p["patient_id"], "slide_id": s["slide_id"], "slide_type": s["slide_type"], "patch_count": s["n_patches"],
              "true_class": p["true_class"], "pred_rna": p["pred_rna"], "prob_rna_true": p["prob_rna_true"], "pred_wsi": p["pred_wsi"], "prob_wsi_pred": p["prob_wsi_pred"],
              "prob_wsi_true": p["prob_wsi_true"], "slide_pred_class": s["slide_pred_class"], "slide_prob_pred": s["slide_prob_pred"], "slide_prob_true": s["slide_prob_true"],
              "pred_mm": p["pred_mm"], "prob_mm_true": p["prob_mm_true"], "evidence_vector_rna": p["evidence_vector_rna"], "evidence_vector_wsi": p["evidence_vector_wsi"],
              "notes": " | ".join(notes)}
    return {**base, **values}


def summary_frame(results: Sequence[ArchetypeResult]) -> pd.DataFrame:
    """Tabla ``selected_candidates.csv`` (una fila por categoría, columnas de :data:`CSV_COLUMNS`)."""
    return pd.DataFrame([candidate_row(r, r.winner) for r in results], columns=list(CSV_COLUMNS))


def _candidate_json(candidate: Candidate) -> dict[str, Any]:
    keep = ("patient_id", "true_class", "pred_rna", "prob_rna_true", "pred_wsi", "prob_wsi_pred", "prob_wsi_true", "pred_mm", "prob_mm_true", "is_consensus",
            "is_error_corrected_by_multimodal", "evidence_vector_rna", "evidence_vector_wsi")
    slide_keys = ("slide_id", "slide_type", "n_patches", "slide_pred_class", "slide_prob_pred", "slide_prob_true", "coherent", "coherent_exact")
    return {"status": candidate.status, "selected": candidate.selected, "patient_reused": candidate.patient_reused, "unmet_exact_conditions": candidate.unmet,
            "patient": {k: _clean(candidate.patient.get(k)) for k in keep}, "slide": {k: _clean(candidate.slide.get(k)) for k in slide_keys},
            "slide_selection_reason": candidate.slide_reason,
            "patient_slides": [{k: _clean(v) for k, v in s.items() if k in slide_keys or k.startswith("slide_prob_")} for s in candidate.all_slides]}


def report_dict(results: Sequence[ArchetypeResult], top_n: int, meta: dict[str, Any]) -> dict[str, Any]:
    """Informe completo: metadatos de trazabilidad, ganadores, Top-N y categorías sin coincidencia exacta."""
    archetypes = []
    for r in results:
        archetypes.append({"key": r.archetype.key, "group": r.archetype.group, "label": r.archetype.label, "status": r.status,
                           "winner": _candidate_json(r.winner) if r.winner else None, "top_candidates": [_candidate_json(c) for c in r.ranked[:top_n]],
                           "n_candidates": {"exact": sum(c.status == EXACT for c in r.ranked), "relaxed": sum(c.status != EXACT for c in r.ranked)},
                           "diagnostics": r.diagnostics})
    return {"meta": meta, "archetypes": archetypes,
            "not_found": [r.archetype.key for r in results if r.status == NOT_FOUND],
            "without_exact_match": [{"archetype": r.archetype.key, "status": r.status} for r in results if r.status != EXACT]}


def console_table(frame: pd.DataFrame) -> str:
    """Resumen tabular limpio (una línea por categoría)."""
    cols = ["archetype", "status", "patient_id", "slide_id", "patch_count", "true_class", "prob_wsi_true", "slide_prob_true", "pred_mm"]
    short = frame.assign(archetype=frame["archetype"].str.slice(0, 24), slide_id=frame["slide_id"].str.split(".").str[0])[cols].copy()
    for c in ("prob_wsi_true", "slide_prob_true"):
        short[c] = short[c].map(lambda v: "-" if v is None or pd.isna(v) else f"{v:.3f}")
    return short.fillna("-").to_string(index=False)


def commands(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Comandos exactos (09b, 09c, 09d, 09a y 09e) para las láminas seleccionadas, agrupados por fase."""
    found = frame[frame["status"] != NOT_FOUND]
    ids = found["slide_id"].tolist()
    run = "PYTHONHASHSEED=42 python scripts/"
    out: dict[str, list[str]] = {"09b_download": [f"{run}09b_download_slides.py --ids " + " ".join(ids)] if ids else [],
                                 "09c_09d_wsi": [], "09a_select_rois": [f"{run}09a_select_rois.py --slide-id " + " ".join(ids)] if ids else [], "09c_09d_roi": [], "09e_panels": []}
    for s in ids:
        out["09c_09d_wsi"] += [f"{run}09c_extract_overlap_features.py --slide-id {s} --mode wsi", f"{run}09d_generate_heatmaps.py --slide-id {s} --mode wsi"]
        out["09c_09d_roi"] += [f"{run}09c_extract_overlap_features.py --slide-id {s} --mode roi --roi-selected", f"{run}09d_generate_heatmaps.py --slide-id {s} --mode both --roi-selected"]
    for tag, group in (("gold_standard", "G1_gold_standard"), ("audit", "G2_audit")):
        sub = found[found["group"] == group]["slide_id"].tolist()
        for mode, name in (("attention", "attention"), ("gradcam_pred", "gradcam")):
            if sub:
                out["09e_panels"].append(f"{run}09e_compose_panels.py --rows " + " ".join(f"{s}:{mode}" for s in sub) + f" --name {tag}_{name}")
    return out
