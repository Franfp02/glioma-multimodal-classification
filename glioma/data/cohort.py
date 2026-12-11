"""Contabilidad de flujo de selección de la cohorte, filtrado multimodal y split macro Train/Test (nivel de paciente)."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from glioma.data.tcga_parser import TARGET_COLUMN
from glioma.utils.config import load_config

RNA_COL: str = "recuento_muestras_rna_primarias"
WSI_COL: str = "recuento_imagenes_wsi"


def output_columns() -> list[str]:
    """Columnas de ``patient_splits.csv`` (orden fijo), derivadas de ``config_global.yaml``."""
    fields = load_config("global")["tcga_download"]["clinical_fields"]
    return [*fields["patient_identifiers"], TARGET_COLUMN, *fields["survival_and_demographics"],
            *fields["target_components"], *fields["molecular_who2021"], *fields["legacy"],
            *fields["sample_counts"], "split", "is_test"]


def criteria_masks(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Máscara booleana de cada criterio, evaluado de forma INDEPENDIENTE."""
    return {
        "clase_valida": table[TARGET_COLUMN].notna(),
        "rna_primario": table[RNA_COL] >= 1,
        "wsi_primaria": table[WSI_COL] >= 1,
    }


def compute_attrition(table: pd.DataFrame) -> dict[str, int]:
    """Cuenta N_inicial, N_clase, N_rna, N_wsi y N_multimodal_final (pacientes únicos)."""
    if table["patient_id"].duplicated().any():
        raise ValueError("La tabla debe tener un paciente por fila")
    masks = criteria_masks(table)
    return {
        "n_inicial": len(table),
        "n_clase": int(masks["clase_valida"].sum()),
        "n_rna": int(masks["rna_primario"].sum()),
        "n_wsi": int(masks["wsi_primaria"].sum()),
        "n_multimodal_final": int(pd.concat(masks.values(), axis=1).all(axis=1).sum()),
    }


def attrition_summary(counts: dict[str, int], split_counts: dict[str, int]) -> pd.DataFrame:
    """Tabla (n y % retenidos/descartados) de cada criterio individual, la intersección y los splits."""
    n0 = counts["n_inicial"]
    rows = [("Cohorte inicial (TCGA-LGG + TCGA-GBM)", n0, n0),
            ("Clase_Molecular valida", counts["n_clase"], n0),
            ("RNA-Seq primario >= 1", counts["n_rna"], n0),
            ("WSI diagnostica primaria >= 1", counts["n_wsi"], n0),
            ("Interseccion: cohorte multimodal final", counts["n_multimodal_final"], n0),
            ("Desarrollo interno (train)", split_counts["train"], counts["n_multimodal_final"]),
            ("Conjunto de prueba independiente (test)", split_counts["test"], counts["n_multimodal_final"])]
    return pd.DataFrame([{
        "criterio": name, "n_retenidos": kept, "pct_retenidos": round(100 * kept / base, 2),
        "n_descartados": base - kept, "pct_descartados": round(100 * (base - kept) / base, 2),
        "n_base": base} for name, kept, base in rows])


def filter_multimodal(table: pd.DataFrame) -> pd.DataFrame:
    """Conserva solo pacientes con clase válida AND >= 1 RNA primario AND >= 1 WSI primaria."""
    keep = pd.concat(criteria_masks(table).values(), axis=1).all(axis=1)
    return table[keep].sort_values("patient_id").reset_index(drop=True)


def split_train_test(cohort: pd.DataFrame, cfg: dict[str, Any], seed: int) -> pd.DataFrame:
    """Hold-out estratificado por ``Clase_Molecular`` a nivel de paciente (80/20 por defecto).

    Args:
        cohort: Cohorte multimodal final (una fila por paciente).
        cfg: Sección ``splits`` de ``config_global.yaml``.
        seed: ``reproducibility.master_seed``.

    Returns:
        Copia con las columnas ``split`` (``'train'``/``'test'``) e ``is_test`` (bool).
    """
    if cfg["split_level"] != "patient_id" or cfg["stratify_by"] != TARGET_COLUMN:
        raise ValueError("El split macro debe ser a nivel patient_id y estratificado por Clase_Molecular")
    _, test_ids = train_test_split(cohort["patient_id"], test_size=cfg["test_size"],
                                   stratify=cohort[cfg["stratify_by"]], random_state=seed)
    out = cohort.copy()
    out["is_test"] = out["patient_id"].isin(set(test_ids))
    out["split"] = out["is_test"].map({True: "test", False: "train"})
    return out
