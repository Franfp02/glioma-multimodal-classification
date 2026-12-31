"""Reglas objetivas de las categorías de caso de las figuras de explicabilidad (09f): condiciones por paciente, relajación de umbrales y ranking.

Cada categoría de caso (:class:`Archetype`) define una lista de condiciones nombradas evaluadas sobre la tabla de pacientes del conjunto de prueba independiente
(``final_test_patient_predictions.csv``) y una clave de ordenación (menor = mejor). Los umbrales se definen en ``config_wsi.yaml ->
explainability.candidates``; ``margin`` los desplaza en sentido permisivo (``RELAXED_FALLBACK``) y NUNCA relaja las condiciones categóricas
(``is_consensus``, igualdad de clases, ``is_error_corrected_by_multimodal``).

Grupo 1 (Gold Standard, una clase cada vez): consenso RNA/WSI, WSI y multimodal aciertan con probabilidad > 0.90 (orden: ``prob_wsi``, ``prob_mm``).
Grupo 2: 2A rescate por RNA-seq, 2B rescate por WSI, 2C frontera y 2D fallo de alta confianza (ver la configuración y los docstrings de abajo).
Aquí ``prob_<m>_true`` es la probabilidad de la clase real y ``prob_<m>_pred`` la de la clase predicha por la modalidad ``m``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

MODALITIES: tuple[str, ...] = ("rna", "wsi", "mm")
EXTRA_COLUMNS: tuple[str, ...] = ("true_class", "pred_rna", "pred_wsi", "pred_mm", "evidence_vector_rna", "evidence_vector_wsi", "is_consensus",
                                  "is_error_corrected_by_multimodal")
GOLD_TIE_COLUMNS: tuple[str, ...] = ("prob_wsi_pred",)          # empate (<= tie_tolerance) -> más parches; después prob_mm
GOLD_THEN_COLUMNS: tuple[str, ...] = ("prob_mm_pred",)
Conditions = list[tuple[str, pd.Series]]


def prepare_patients(frame: pd.DataFrame, classes: Sequence[str]) -> pd.DataFrame:
    """Tabla de pacientes con ``prob_<m>_true``, ``prob_<m>_pred`` y ``wsi_second_class`` añadidas.

    Raises:
        ValueError: Si faltan columnas, hay ``patient_id`` repetidos, clases desconocidas o la clase predicha no es el ``argmax`` de las probabilidades.
    """
    needed = list(EXTRA_COLUMNS) + [f"prob_{m}_{c}" for m in MODALITIES for c in classes]
    missing = [c for c in needed + ["patient_id"] if c not in frame.columns]
    if missing:
        raise ValueError(f"Faltan columnas en las predicciones: {missing}")
    if frame["patient_id"].duplicated().any():
        raise ValueError("Hay patient_id repetidos en las predicciones")
    out, index = frame.copy().reset_index(drop=True), {c: i for i, c in enumerate(classes)}
    rows = np.arange(len(out))
    for column in ("true_class", "pred_rna", "pred_wsi", "pred_mm"):
        if not out[column].isin(index).all():
            raise ValueError(f"{column}: clases fuera de {list(classes)}")
    for modality in MODALITIES:
        probs = out[[f"prob_{modality}_{c}" for c in classes]].to_numpy(dtype=float)
        pred = out[f"pred_{modality}"].map(index).to_numpy()
        if not np.array_equal(pred, probs.argmax(axis=1)):
            raise ValueError(f"pred_{modality} no coincide con el argmax de prob_{modality}_*")
        out[f"prob_{modality}_true"] = probs[rows, out["true_class"].map(index).to_numpy()]
        out[f"prob_{modality}_pred"] = probs[rows, pred]
        if modality == "wsi":
            out["wsi_second_class"] = [classes[i] for i in np.argsort(-probs, axis=1)[:, 1]]
    return out


def _gt(series: pd.Series, threshold: float, margin: float) -> tuple[pd.Series, float]:
    return series > threshold - margin, threshold - margin


def _lt(series: pd.Series, threshold: float, margin: float) -> tuple[pd.Series, float]:
    return series < threshold + margin, threshold + margin


def gold_conditions(cls: str) -> Callable[[pd.DataFrame, float, dict[str, Any]], Conditions]:
    """Grupo 1 para la clase ``cls``: consenso y aciertos de WSI y multimodal con ``prob > gold.prob_min``."""
    def build(df: pd.DataFrame, margin: float, th: dict[str, Any]) -> Conditions:
        wsi, mm = _gt(df["prob_wsi_pred"], th["gold"]["prob_min"], margin), _gt(df["prob_mm_pred"], th["gold"]["prob_min"], margin)
        return [(f"true_class == {cls}", df["true_class"] == cls), ("is_consensus", df["is_consensus"].astype(bool)),
                ("pred_wsi == true_class", df["pred_wsi"] == df["true_class"]), ("pred_mm == true_class", df["pred_mm"] == df["true_class"]),
                (f"prob_wsi > {wsi[1]:.2f}", wsi[0]), (f"prob_mm > {mm[1]:.2f}", mm[0])]
    return build


def rescue_rna_conditions(df: pd.DataFrame, margin: float, th: dict[str, Any]) -> Conditions:
    """2A: multimodal corrige; WSI falla con ``prob_wsi_true < 0.50``; RNA-seq acierta con ``prob_rna_true > 0.85``."""
    wsi, rna = _lt(df["prob_wsi_true"], th["rescue_rna"]["wsi_true_max"], margin), _gt(df["prob_rna_true"], th["rescue_rna"]["rna_true_min"], margin)
    return [("is_error_corrected_by_multimodal", df["is_error_corrected_by_multimodal"].astype(bool)), ("pred_wsi != true_class", df["pred_wsi"] != df["true_class"]),
            (f"prob_wsi_true < {wsi[1]:.2f}", wsi[0]), ("pred_rna == true_class", df["pred_rna"] == df["true_class"]), (f"prob_rna_true > {rna[1]:.2f}", rna[0])]


def rescue_wsi_conditions(df: pd.DataFrame, margin: float, th: dict[str, Any]) -> Conditions:
    """2B: multimodal corrige; RNA-seq falla; WSI acierta con ``prob_wsi_true > 0.85``."""
    wsi = _gt(df["prob_wsi_true"], th["rescue_wsi"]["wsi_true_min"], margin)
    return [("is_error_corrected_by_multimodal", df["is_error_corrected_by_multimodal"].astype(bool)), ("pred_rna != true_class", df["pred_rna"] != df["true_class"]),
            ("pred_wsi == true_class", df["pred_wsi"] == df["true_class"]), (f"prob_wsi_true > {wsi[1]:.2f}", wsi[0])]


def borderline_conditions(df: pd.DataFrame, margin: float, th: dict[str, Any]) -> Conditions:
    """2C: WSI acierta con probabilidad limítrofe ``0.40 <= prob_wsi <= 0.55``."""
    lo, hi = th["borderline"]["prob_low"] - margin, th["borderline"]["prob_high"] + margin
    return [("pred_wsi == true_class", df["pred_wsi"] == df["true_class"]), (f"{lo:.2f} <= prob_wsi <= {hi:.2f}", df["prob_wsi_true"].between(lo, hi))]


def failure_conditions(df: pd.DataFrame, margin: float, th: dict[str, Any]) -> Conditions:
    """2D: WSI falla con ``prob_wsi`` (de la clase errónea) ``> 0.80``."""
    wsi = _gt(df["prob_wsi_pred"], th["failure"]["wsi_pred_min"], margin)
    return [("pred_wsi != true_class", df["pred_wsi"] != df["true_class"]), (f"prob_wsi_pred > {wsi[1]:.2f}", wsi[0])]


def rank_gold(df: pd.DataFrame, th: dict[str, Any]) -> pd.DataFrame:
    """``prob_wsi`` descendente y ``prob_mm`` como desempate (``prob_wsi`` a ``gold.tie_tolerance`` empatan: gana la lámina con más parches y después ``prob_mm``, en :func:`patch_tiebreak`)."""
    return pd.DataFrame({"k1": -df["prob_wsi_pred"], "k2": -df["prob_mm_pred"]})


def rank_rescue_rna(df: pd.DataFrame, th: dict[str, Any]) -> pd.DataFrame:
    """Mayor ``prob_rna_true - prob_wsi_true``."""
    return pd.DataFrame({"k1": -(df["prob_rna_true"] - df["prob_wsi_true"])})


def rank_rescue_wsi(df: pd.DataFrame, th: dict[str, Any]) -> pd.DataFrame:
    """Mayor ``prob_wsi``; desempate por ``prob_wsi_true - prob_rna_true``."""
    return pd.DataFrame({"k1": -df["prob_wsi_true"], "k2": -(df["prob_wsi_true"] - df["prob_rna_true"])})


def rank_borderline(df: pd.DataFrame, th: dict[str, Any]) -> pd.DataFrame:
    """Clases IDH-mutadas primero; después aquellas cuya 2ª clase de WSI es la otra variante mutada; después ``|prob_wsi - 0.475|`` ascendente."""
    mutated = df["true_class"].str.startswith("IDH_Mut")
    other_mut = df["wsi_second_class"].str.startswith("IDH_Mut") & (df["wsi_second_class"] != df["true_class"])
    return pd.DataFrame({"k1": (~mutated).astype(int), "k2": (~(mutated & other_mut)).astype(int),
                         "k3": (df["prob_wsi_true"] - th["borderline"]["prob_center"]).abs()})


def rank_failure(df: pd.DataFrame, th: dict[str, Any]) -> pd.DataFrame:
    """Mayor ``prob_wsi`` errónea."""
    return pd.DataFrame({"k1": -df["prob_wsi_pred"]})


@dataclass(frozen=True)
class Archetype:
    """Categoría de caso: condiciones por paciente, ordenación, tipo de regla de lámina (``correct``, ``fail``, ``border``, ``failure``) y su bloque de umbrales (``th_key``)."""

    key: str
    group: str
    label: str
    conditions: Callable[[pd.DataFrame, float, dict[str, Any]], Conditions]
    rank: Callable[[pd.DataFrame, dict[str, Any]], pd.DataFrame]
    slide_rule: str
    th_key: str
    tie_columns: tuple[str, ...] = ()           # columnas de probabilidad cuyo empate (<= tie_tolerance) se resuelve por nº de parches de la lámina elegida
    tie_then: tuple[str, ...] = ()              # columnas (descendentes) que desempatan DESPUÉS del nº de parches


def build_archetypes(classes: Sequence[str]) -> list[Archetype]:
    """Las 7 categorías en orden de resolución: Grupo 1 (una clase cada uno) y Grupo 2 (2A-2D)."""
    gold = [Archetype(f"1_{c}", "G1_gold_standard", f"Gold Standard {c}", gold_conditions(c), rank_gold, "correct", "gold",
                       GOLD_TIE_COLUMNS, GOLD_THEN_COLUMNS) for c in classes]
    audit = [Archetype("2A", "G2_audit", "Discordancia rescatada por RNA-seq", rescue_rna_conditions, rank_rescue_rna, "fail", "rescue_rna"),
             Archetype("2B", "G2_audit", "Discordancia rescatada por WSI", rescue_wsi_conditions, rank_rescue_wsi, "correct", "rescue_wsi"),
             Archetype("2C", "G2_audit", "Frontera / confianza tímida", borderline_conditions, rank_borderline, "border", "borderline"),
             Archetype("2D", "G2_audit", "Fallo de alta confianza (Safety Audit)", failure_conditions, rank_failure, "failure", "failure")]
    return gold + audit


def passing_mask(archetype: Archetype, df: pd.DataFrame, margin: float, th: dict[str, Any]) -> pd.Series:
    """Pacientes que cumplen TODAS las condiciones de la categoría con ese ``margin``."""
    mask = pd.Series(True, index=df.index)
    for _, condition in archetype.conditions(df, margin, th):
        mask &= condition
    return mask


def cumulative_counts(archetype: Archetype, df: pd.DataFrame, margin: float, th: dict[str, Any]) -> list[dict[str, Any]]:
    """Pacientes que superan cada filtro (diagnóstico de ``NOT_FOUND``): ``[{condition, n_remaining}]``."""
    mask, out = pd.Series(True, index=df.index), []
    for name, condition in archetype.conditions(df, margin, th):
        mask &= condition
        out.append({"condition": name, "n_remaining": int(mask.sum())})
    return out


def ranked(archetype: Archetype, df: pd.DataFrame, th: dict[str, Any]) -> pd.DataFrame:
    """``df`` ordenado por la clave de la categoría (estable; desempate final por ``patient_id``)."""
    keys = archetype.rank(df, th).assign(patient_id=df["patient_id"].to_numpy())
    return df.loc[keys.sort_values(list(keys.columns), kind="stable").index]


def patch_tiebreak(df: pd.DataFrame, columns: Sequence[str], tolerance: float, patches: Mapping[str, int], then: Sequence[str] = ()) -> pd.DataFrame:
    """Ordena ``df`` por ``columns`` (probabilidad descendente, en cascada) tratando como empate a las que distan ``<= tolerance`` del líder del grupo.

    Dentro de cada empate (en TODAS las columnas) gana el paciente cuya lámina elegida tiene más parches (``patches[patient_id]``); después desempatan las columnas ``then`` (descendentes) y
    por último ``patient_id``.
    El grupo se define respecto a su líder (no por encadenamiento), de modo que el orden es determinista y no transitivo-dependiente.
    """
    if df.empty:
        return df
    if not columns:
        order = df.assign(_n=df["patient_id"].map(patches).fillna(0)).sort_values(["_n", *then, "patient_id"], ascending=[False] + [False] * len(then) + [True], kind="stable")
        return df.loc[order.index]
    rest, parts = df.sort_values([columns[0], "patient_id"], ascending=[False, True], kind="stable"), []
    while len(rest):
        inside = rest[columns[0]] >= rest[columns[0]].iloc[0] - tolerance
        parts.append(patch_tiebreak(rest[inside], columns[1:], tolerance, patches, then))
        rest = rest[~inside]
    return pd.concat(parts)
