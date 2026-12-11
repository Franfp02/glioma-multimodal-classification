"""Preprocesador transcriptómico con estado congelado, común al torneo y al ajuste definitivo.

Encapsula los pasos de :mod:`glioma.data.rnaseq_preproc` (``filterByExpr``, TMM con muestra de referencia,
``log2(CPM_TMM + prior)`` y Z-score). El ajuste se realiza con las muestras de entrenamiento que se indiquen, ya sea la
partición de entrenamiento de una partición del torneo o el 100 % de la cohorte de desarrollo limpia (532 pacientes) del ajuste definitivo, y el mismo objeto proyecta después las
muestras nuevas. El estado se guarda en formatos no ejecutables (``.npz`` con los *arrays* y ``.json`` con los
escalares), de modo que el *script* de evaluación del conjunto de prueba independiente pueda reproducir la proyección sin volver a abrir la
cohorte de desarrollo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from glioma.data.rnaseq_preproc import TmmState, apply_zscore, log2_cpm_tmm, project_log2_cpm, zscore_columns
from glioma.utils.atomic_io import write_json_atomic

ARRAYS_FILE = "rna_preprocessor.npz"
SCALARS_FILE = "rna_preprocessor.json"


@dataclass
class RnaPreprocessor:
    """Estado congelado del preprocesamiento: TMM (con filtro y referencia) y media/desviación por gen.

    Attributes:
        tmm_state: Genes de entrada, máscara ``filterByExpr``, muestra de referencia y escala geométrica.
        mean: Media por gen retenido (Z-score de entrenamiento).
        std: Desviación típica por gen retenido (``ddof=0``; 1 si la varianza es nula).
        info: Trazabilidad del ajuste (genes de entrada/retenidos, rango de factores TMM, nº de muestras...).
    """

    tmm_state: TmmState
    mean: np.ndarray
    std: np.ndarray
    info: dict[str, Any]

    @property
    def gene_ids(self) -> np.ndarray:
        """Genes retenidos (columnas de la matriz transformada), en orden."""
        return np.asarray(self.tmm_state.kept_gene_ids)

    @classmethod
    def fit(cls, counts: pd.DataFrame, groups: Sequence[str], pre_cfg: dict[str, Any]) -> tuple["RnaPreprocessor", np.ndarray]:
        """Ajusta el preprocesamiento con todas las muestras de ``counts`` (solo entrenamiento).

        Args:
            counts: Conteos crudos genes x pacientes.
            groups: ``Clase_Molecular`` de cada paciente (orden de las columnas), para el diseño de ``filterByExpr``.
            pre_cfg: Sección ``preprocessing`` de ``config_rnaseq.yaml``.

        Returns:
            ``(preprocesador, matriz Z-score de entrenamiento [pacientes x genes retenidos])``.
        """
        fit = log2_cpm_tmm(counts, list(groups), pre_cfg["edger_filter_by_expr"], pre_cfg["tmm_normalization"])
        zs = pre_cfg["zscore_scaling"]
        x, mean, std = zscore_columns(fit.log_cpm.to_numpy(), zs["with_mean"], zs["with_std"])
        info = {"tmm_ref_sample": fit.tmm_state.ref_sample, "n_genes_input": fit.n_genes_input, "n_genes_kept": fit.n_genes_kept,
                "tmm_log_gm_raw": fit.tmm_state.log_gm_raw, "norm_factor_min": float(fit.norm_factors.min()),
                "norm_factor_max": float(fit.norm_factors.max()), "n_samples": int(counts.shape[1])}
        return cls(fit.tmm_state, mean, std, info), x

    def transform(self, counts: pd.DataFrame) -> np.ndarray:
        """Proyecta conteos nuevos (genes x muestras, mismos genes y orden que el ajuste) a la matriz Z-score."""
        return apply_zscore(project_log2_cpm(counts, self.tmm_state).to_numpy(), self.mean, self.std)

    def save(self, directory: Path) -> list[Path]:
        """Guarda arrays (``.npz``, sin ``pickle``) y escalares (``.json``) en ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        state = self.tmm_state
        np.savez_compressed(directory / ARRAYS_FILE, gene_ids=np.asarray(state.gene_ids, dtype=str), keep=state.keep,
                            ref_counts=state.ref_counts, mean=self.mean, std=self.std)
        write_json_atomic({"ref_index": int(state.ref_index), "ref_sample": state.ref_sample, "log_gm_raw": float(state.log_gm_raw),
                           "prior_count": float(state.prior_count), "info": self.info}, directory / SCALARS_FILE)
        return [directory / ARRAYS_FILE, directory / SCALARS_FILE]

    @classmethod
    def load(cls, directory: Path) -> "RnaPreprocessor":
        """Reconstruye el preprocesador guardado con :meth:`save`."""
        directory = Path(directory)
        scalars = json.loads((directory / SCALARS_FILE).read_text(encoding="utf-8"))
        with np.load(directory / ARRAYS_FILE, allow_pickle=False) as arrays:
            state = TmmState(gene_ids=pd.Index(arrays["gene_ids"]), keep=arrays["keep"].astype(bool), ref_index=scalars["ref_index"],
                             ref_sample=scalars["ref_sample"], ref_counts=arrays["ref_counts"], log_gm_raw=scalars["log_gm_raw"],
                             prior_count=scalars["prior_count"])
            return cls(state, arrays["mean"], arrays["std"], scalars["info"])
