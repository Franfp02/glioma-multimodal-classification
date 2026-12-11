"""Selección por niveles de los candidatos de cada arquetipo (09f): ``EXACT_MATCH`` -> ``RELAXED_FALLBACK`` (umbrales +-0.10) -> ``NOT_FOUND``.

Para cada arquetipo: (1) pacientes que cumplen las condiciones, ordenados por su clave; (2) para cada uno la lámina elegida con
:func:`glioma.explainability.candidate_slides.choose_slide` (un paciente sin lámina coherente no es válido en ese nivel); (3) si no hay válidos exactos se
repite con los umbrales relajados, anotando qué condiciones exactas incumple el candidato. En el Grupo 1, ``prob_wsi`` a ``<= gold.tie_tolerance`` (1e-3) del líder del grupo
cuenta como empate y gana el paciente cuya lámina elegida tiene más parches (después ``prob_mm``). Los candidatos se ordenan primero los exactos y después los relajados.
El ganador evita los pacientes ya elegidos en arquetipos anteriores (Grupo 1 y 2A-2D) mientras exista una alternativa del mismo nivel; si no, se repite y se marca.
Nunca lanza excepción por falta de coincidencias: devuelve ``NOT_FOUND`` con el diagnóstico de cuántos pacientes sobreviven tras cada condición.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import pandas as pd

from glioma.explainability.candidate_rules import Archetype, cumulative_counts, passing_mask, patch_tiebreak, ranked
from glioma.explainability.candidate_slides import choose_slide

logger = logging.getLogger(__name__)
EXACT, RELAXED, NOT_FOUND = "EXACT_MATCH", "RELAXED_FALLBACK", "NOT_FOUND"


@dataclass
class Candidate:
    """Paciente y lámina candidatos con su nivel (``status``), condiciones exactas incumplidas y motivo de la lámina."""

    patient: dict[str, Any]
    slide: dict[str, Any]
    all_slides: list[dict[str, Any]]
    status: str
    unmet: list[str]
    slide_reason: str
    patient_reused: bool = False
    selected: bool = False


@dataclass
class ArchetypeResult:
    """Resultado de un arquetipo: estado, ganador (si existe), candidatos ordenados y diagnóstico de condiciones."""

    archetype: Archetype
    status: str
    winner: Optional[Candidate]
    ranked: list[Candidate] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _tier(archetype: Archetype, patients: pd.DataFrame, slides: pd.DataFrame, cfg: dict[str, Any], margin: float, skip: set[str]
          ) -> tuple[list[Candidate], dict[str, Any]]:
    """Candidatos válidos (condiciones de paciente y lámina coherente) con ese ``margin`` y diagnóstico del nivel."""
    mask = passing_mask(archetype, patients, margin, cfg)
    ordered = ranked(archetype, patients[mask], cfg)
    found, no_slide = [], []
    choices = {p["patient_id"]: choose_slide(slides, p, archetype.slide_rule, cfg[archetype.th_key], cfg, margin)
               for _, p in ordered.iterrows() if p["patient_id"] not in skip}
    if archetype.tie_columns:                       # Gold: probabilidades empatadas (<= tie_tolerance) -> gana la lámina elegida con más parches
        patches = {pid: int(c[0]["n_patches"]) for pid, c in choices.items() if c is not None}
        ordered = patch_tiebreak(ordered, archetype.tie_columns, float(cfg[archetype.th_key]["tie_tolerance"]), patches, archetype.tie_then)
    for _, patient in ordered.iterrows():
        if patient["patient_id"] in skip:
            continue
        choice = choices[patient["patient_id"]]
        if choice is None:
            no_slide.append(patient["patient_id"])
            continue
        slide, reason, pool = choice
        unmet = [] if margin == 0.0 else _unmet(archetype, patients, patient["patient_id"], cfg, bool(slide["coherent_exact"]))
        status = EXACT if margin == 0.0 or not unmet else RELAXED
        found.append(Candidate(patient.to_dict(), slide.to_dict(), pool.to_dict("records"), status, unmet, reason))
    diag = {"margin": margin, "n_patients_pass_conditions": int(mask.sum()), "conditions": cumulative_counts(archetype, patients, margin, cfg),
            "n_without_coherent_slide": len(no_slide), "patients_without_coherent_slide": no_slide, "n_valid_candidates": len(found)}
    return found, diag


def _unmet(archetype: Archetype, patients: pd.DataFrame, patient_id: str, cfg: dict[str, Any], slide_exact: bool) -> list[str]:
    """Condiciones EXACTAS (margen 0) que incumple el paciente, más la lámina si solo es coherente con el margen relajado."""
    row = patients[patients["patient_id"] == patient_id]
    unmet = [name for name, cond in archetype.conditions(row, 0.0, cfg) if not bool(cond.iloc[0])]
    return unmet + ([] if slide_exact else [f"lámina coherente (regla '{archetype.slide_rule}') solo con umbral relajado"])


def select_archetype(archetype: Archetype, patients: pd.DataFrame, slides: pd.DataFrame, cfg: dict[str, Any], used: set[str]) -> ArchetypeResult:
    """Ganador y candidatos de un arquetipo; ``used`` son los pacientes ya elegidos (se evitan si hay alternativa del mismo nivel)."""
    exact, diag_exact = _tier(archetype, patients, slides, cfg, 0.0, set())
    result = ArchetypeResult(archetype, NOT_FOUND, None, [], {"exact": diag_exact})
    relaxed, diag_relaxed = _tier(archetype, patients, slides, cfg, float(cfg["relax_margin"]), {c.patient["patient_id"] for c in exact})
    result.diagnostics["relaxed"] = diag_relaxed
    result.ranked = exact + relaxed
    pool = exact or relaxed
    if not pool:
        logger.warning("%s (%s): NOT_FOUND | condiciones exactas %s", archetype.key, archetype.label, diag_exact["conditions"])
        return result
    fresh = [c for c in pool if c.patient["patient_id"] not in used]
    winner = (fresh or pool)[0]
    winner.selected, winner.patient_reused = True, not fresh
    result.winner, result.status = winner, winner.status
    logger.info("%s (%s): %s | %s | %s%s", archetype.key, archetype.label, winner.status, winner.patient["patient_id"], winner.slide["slide_id"],
                " | PACIENTE REPETIDO (sin alternativa del mismo nivel)" if winner.patient_reused else "")
    return result


def select_all(archetypes: Sequence[Archetype], patients: pd.DataFrame, slides: pd.DataFrame, cfg: dict[str, Any]) -> list[ArchetypeResult]:
    """Resuelve los arquetipos en orden acumulando los pacientes elegidos para no repetirlos."""
    used: set[str] = set()
    results = []
    for archetype in archetypes:
        result = select_archetype(archetype, patients, slides, cfg, used)
        if result.winner is not None:
            used.add(result.winner.patient["patient_id"])
        results.append(result)
    return results
