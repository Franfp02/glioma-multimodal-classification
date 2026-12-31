"""Elección de la lámina concreta (``slide_id``) de cada paciente candidato (09f).

Orden de prioridad (``choose_slide``):

1. **Calidad tisular:** se descartan las láminas con ``n_patches < min_patches`` si el paciente tiene otras con más tejido.
2. **Tipo de corte:** diagnósticos en parafina (``DX1`` > ``DX2`` > otros ``DX*``) antes que congelados (``TS``/``BS``), salvo que solo haya congelados.
3. **Coherencia con la categoría** (reglas de :func:`slide_coherence`; los umbrales se relajan con ``margin``); si ninguna lámina es coherente el paciente no es válido.
4. Entre las coherentes gana la de mejor puntuación; las que quedan a ``<= score_tolerance`` de la mejor se consideran equivalentes y desempata el tipo de corte.

Reglas de coherencia por tipo: ``correct`` (acierta ``true_class`` con ``slide_prob_true > 0.85``; gana la mayor), ``fail`` (falla ``true_class`` o ``slide_prob_true < 0.50``;
gana la menor), ``border`` (acierta ``true_class``; gana la ``slide_prob_true`` más cercana al rango ``[0.40, 0.55]``, aunque quede fuera: la frontera a nivel de paciente puede deberse
a que sus láminas discrepan entre sí; el motivo lo indica) y ``failure`` (comete el mismo error que el paciente
con ``slide_prob_pred > 0.75``; gana la mayor).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import pandas as pd

DIAGNOSTIC: str = "DX"


def slide_frame(slides: pd.DataFrame, patients: pd.DataFrame, classes: Sequence[str]) -> pd.DataFrame:
    """Añade a las láminas ``true_class``, ``slide_prob_pred`` (de ``slide_pred_class``) y ``slide_prob_true`` (de la clase real del paciente).

    Raises:
        ValueError: Si alguna lámina pertenece a un paciente ausente de ``patients``.
    """
    true = patients.set_index("patient_id")["true_class"]
    if not slides["patient_id"].isin(true.index).all():
        raise ValueError("Hay láminas de pacientes que no están en las predicciones")
    out = slides.copy()
    out["true_class"] = out["patient_id"].map(true)
    probs = out[[f"slide_prob_{c}" for c in classes]].to_numpy()
    index = {c: i for i, c in enumerate(classes)}
    rows = range(len(out))
    out["slide_prob_pred"] = probs[rows, out["slide_pred_class"].map(index).to_numpy()]
    out["slide_prob_true"] = probs[rows, out["true_class"].map(index).to_numpy()]
    return out


def type_rank(kind: str, number: int) -> int:
    """``DX1`` 0, ``DX2`` 1, otros ``DX*`` 2, congelados (``TS``/``BS``/otros) 3."""
    if kind != DIAGNOSTIC:
        return 3
    return 0 if number == 1 else 1 if number == 2 else 2


def slide_coherence(rule: str, slides: pd.DataFrame, patient: pd.Series, th: dict[str, Any], margin: float) -> tuple[pd.Series, pd.Series]:
    """``(coherente, puntuación)`` de cada lámina del paciente según la regla de la categoría (mayor puntuación = mejor).

    Raises:
        ValueError: Si ``rule`` no es una de ``correct``, ``fail``, ``border`` o ``failure``.
    """
    right = slides["slide_pred_class"] == slides["true_class"]
    if rule == "correct":
        floor = th["slide_true_min"] - margin
        return right & (slides["slide_prob_true"] > floor), slides["slide_prob_true"]
    if rule == "fail":
        return (~right) | (slides["slide_prob_true"] < th["slide_true_max"] + margin), -slides["slide_prob_true"]
    if rule == "border":
        lo, hi = th["prob_low"], th["prob_high"]
        distance = (lo - slides["slide_prob_true"]).clip(lower=0) + (slides["slide_prob_true"] - hi).clip(lower=0)
        return right, -distance                                               # coherente = acierta; gana la más cercana al rango (puede quedar fuera de él)
    if rule == "failure":
        same_error = slides["slide_pred_class"] == patient["pred_wsi"]
        return same_error & (slides["slide_pred_class"] != slides["true_class"]) & (slides["slide_prob_pred"] > th["slide_pred_min"] - margin), slides["slide_prob_pred"]
    raise ValueError(f"Regla de lámina desconocida: {rule}")


def choose_slide(slides: pd.DataFrame, patient: pd.Series, rule: str, th: dict[str, Any], general: dict[str, Any], margin: float
                 ) -> Optional[tuple[pd.Series, str, pd.DataFrame]]:
    """Lámina elegida del paciente, el motivo y la tabla de sus láminas con la coherencia; ``None`` si ninguna es coherente.

    ``th`` son los umbrales de la categoría (p. ej. ``rescue_rna``) y ``general`` el bloque ``candidates`` completo (``min_patches``, ``score_tolerance``).
    """
    pool = slides[slides["patient_id"] == patient["patient_id"]].copy()
    if pool.empty:
        return None
    pool["type_rank"] = [type_rank(k, n) for k, n in zip(pool["slide_type"], pool["slide_number"])]
    coherent, score = slide_coherence(rule, pool, patient, th, 0.0)
    pool["coherent_exact"] = coherent
    coherent, score = slide_coherence(rule, pool, patient, th, margin)
    pool["coherent"], pool["score"] = coherent, score
    notes = []
    candidates = pool
    if (candidates["n_patches"] >= general["min_patches"]).any():
        dropped = int((candidates["n_patches"] < general["min_patches"]).sum())
        candidates = candidates[candidates["n_patches"] >= general["min_patches"]]
        notes += [f"{dropped} lámina(s) <{general['min_patches']} parches descartada(s)"] if dropped else []
    if (candidates["type_rank"] < 3).any():
        candidates = candidates[candidates["type_rank"] < 3]
    candidates = candidates[candidates["coherent"]]
    if candidates.empty:
        return None
    near = candidates[candidates["score"] >= candidates["score"].max() - general["score_tolerance"]]
    best = near.sort_values(["type_rank", "score", "slide_id"], ascending=[True, False, True], kind="stable").iloc[0]
    if rule == "border":
        notes.append(f"slide_prob_true={best['slide_prob_true']:.3f} " + ("DENTRO" if best["score"] >= 0 else f"FUERA (a {-best['score']:.3f}) ") + "del rango limítrofe")
    reason = f"{best['slide_type']}{best['slide_number']} | {len(pool)} lámina(s) del paciente | {'; '.join(notes + [f'coherente ({rule})'])}"
    return best, reason, pool
