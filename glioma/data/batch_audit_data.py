"""Matriz transcriptómica de 06a para la auditoría de ruido técnico (script 08): solo la cohorte de desarrollo limpia (532 pacientes).

Reproduce con el preprocesador CONGELADO de 06a (``filterByExpr`` + TMM + ``log2(CPM_TMM + 1)`` y Z-score, ajustados con el 100 % de la
cohorte) las dos matrices que usa la auditoría:

* ``log_cpm``: ``log2(CPM_TMM + 1)`` (entrada de ``limma``, ``variancePartition`` y GSEA).
* ``zscore``: Z-score por gen (PCA y medianas del SAR).

Únicamente se lee ``counts_train_eda_clean`` (``load_tournament_data`` rechaza el conjunto de prueba independiente y exige ``split == 'train'``) y se comprueba
que los pacientes de 06a coinciden con los de la matriz. Las muestras de test nunca se abren.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from glioma.data.rna_preprocessor import RnaPreprocessor
from glioma.data.rnaseq_fold import load_tournament_data
from glioma.data.rnaseq_preproc import apply_zscore, project_log2_cpm

logger = logging.getLogger(__name__)
METADATA_NAME = "final_rnaseq_metadata.json"
CENTRE_COLUMN = "Centro_Secuenciacion"


@dataclass
class AuditData:
    """Matrices y metadatos de los pacientes de desarrollo limpios.

    Attributes:
        log_cpm: ``log2(CPM_TMM + 1)`` pacientes x genes retenidos (columnas = ``gene_id``).
        zscore: Z-score de 06a, mismas dimensiones.
        meta: ``Clase_Molecular`` y ``Centro_Secuenciacion`` indexados por ``patient_id`` (mismo orden que las filas).
        symbols: Símbolo HGNC por ``gene_id`` retenido.
        groups: ``{grupo: DataFrame[gene_id, gene_symbol]}`` con los genes de cada modelo transcriptómico definitivo de 06a.
        classes: Orden de las clases.
    """

    log_cpm: pd.DataFrame
    zscore: pd.DataFrame
    meta: pd.DataFrame
    symbols: pd.Series
    groups: dict[str, pd.DataFrame]
    classes: list[str]

    @property
    def centres(self) -> list[str]:
        """Centros de secuenciación presentes, ordenados."""
        return sorted(self.meta[CENTRE_COLUMN].unique())


def read_final_metadata(model_dir: Path) -> dict[str, Any]:
    """``final_rnaseq_metadata.json`` de 06a (pacientes de entrenamiento y genes de cada modelo)."""
    return json.loads((Path(model_dir) / METADATA_NAME).read_text(encoding="utf-8"))


def group_genes(metadata: Mapping[str, Any], names: list[str]) -> dict[str, pd.DataFrame]:
    """Genes (``gene_id`` y símbolo) de los modelos ``names`` de 06a; error si falta alguno."""
    models = {m["group"]: m for m in metadata["models"]}
    missing = [n for n in names if n not in models]
    if missing:
        raise ValueError(f"Grupos ausentes en {METADATA_NAME}: {missing}")
    return {n: pd.DataFrame({"gene_id": models[n]["gene_ids"], "gene_symbol": models[n]["symbols"]}) for n in names}


def load_audit_data(paths: Mapping[str, Path], cfg_g: dict[str, Any], cfg_r: dict[str, Any]) -> AuditData:
    """Matrices de 06a de los 532 pacientes de desarrollo limpios y los genes de los grupos auditados.

    Raises:
        ValueError: Si los pacientes de 06a no están en la matriz de desarrollo o hay pacientes sin metadatos.
    """
    model_dir = Path(paths["final_models_dir"]) / "rnaseq"
    metadata = read_final_metadata(model_dir)
    patients = sorted(metadata["patients"])
    data = load_tournament_data(paths, cfg_r["final_models"]["input_counts"])
    absent = sorted(set(patients) - set(data.counts.columns))
    if absent:
        raise ValueError(f"{len(absent)} pacientes de 06a no están en la matriz de desarrollo, p. ej. {absent[:3]}")
    pre = RnaPreprocessor.load(model_dir)
    counts = data.counts[patients].loc[pre.tmm_state.gene_ids]
    log_cpm = project_log2_cpm(counts, pre.tmm_state)
    zscore = pd.DataFrame(apply_zscore(log_cpm.to_numpy(), pre.mean, pre.std), index=log_cpm.index, columns=log_cpm.columns)
    meta_all = pd.read_csv(paths["transcriptomics_metadata_csv"], dtype=str, keep_default_na=False).drop_duplicates("patient_id")
    meta = meta_all.set_index("patient_id").loc[patients, [cfg_g["project"]["target_variable"], CENTRE_COLUMN]]
    if (meta == "").any().any():
        raise ValueError("Pacientes de desarrollo sin Clase_Molecular o Centro_Secuenciacion")
    annotation = data.symbols.reindex(log_cpm.columns)
    groups = group_genes(metadata, list(cfg_r["batch_audit"]["groups"]))
    for name, table in groups.items():
        if not set(table["gene_id"]) <= set(log_cpm.columns):
            raise ValueError(f"Genes de {name} fuera de los retenidos por filterByExpr")
    logger.info("Auditoría: %d pacientes x %d genes (log2CPM y Z-score de 06a); grupos %s", *log_cpm.shape,
                {k: len(v) for k, v in groups.items()})
    return AuditData(log_cpm, zscore, meta.rename(columns={cfg_g["project"]["target_variable"]: "Clase_Molecular"}), annotation, groups,
                     list(cfg_g["project"]["classes"]))


def contingency(meta: pd.DataFrame) -> pd.DataFrame:
    """Tabla Clase_Molecular x Centro_Secuenciacion."""
    return pd.crosstab(meta["Clase_Molecular"], meta[CENTRE_COLUMN])

