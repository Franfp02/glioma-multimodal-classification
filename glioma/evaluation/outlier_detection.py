"""Detección de outliers aleatorios en cohortes grandes (N > 500): criterios robustos y test de aleatoriedad.

``DeltaSNR`` se diluye ~1/N (con N = 532 una muestra mueve el SNR < 0.1 dB), por lo que la decisión se basa en un criterio de
**consenso** de dos señales independientes:

A. ``z_MAD`` de ``DeltaSNR_i`` (Iglewicz-Hoaglin, ``0.6745 (x - mediana) / MAD``) > umbral: la muestra *perjudica* la
   separación de clases. Por sí sola marca una fracción fija de la cola (``DeltaSNR`` es asimétrico), de ahí el consenso.
B. Distancia de Mahalanobis **robusta (MCD) dentro de cada estrato** ``Clase_Molecular x Centro_Secuenciacion`` en
   PC1-PC2, con p-valor ``chi2(df = n_pcs)`` y control de FWER (Bonferroni sobre las muestras evaluadas). La
   estratificación es imprescindible: un Mahalanobis global marca como outliers a grupos enteros de lote/biología.

**Test de aleatoriedad.** Un outlier técnico "aleatorio" debe repartirse sin patrón entre estratos. Si los candidatos
(>= ``min_candidates_for_test``) se concentran en algún estrato (Fisher r x c, ``p < randomness_alpha``), reflejan
subestructura biológica o de lote, no fallos puntuales: se **retienen** y se documentan en la lista de vigilancia.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import MinCovDet

from glioma.utils.r_bridge import r_fisher_test

logger = logging.getLogger(__name__)
MAD_SCALE = 0.6745


@dataclass
class OutlierDecision:
    """Resultado de la decisión de descarte."""

    diagnostics: pd.DataFrame          # una fila por muestra con todas las métricas y banderas
    removed_robust: pd.Series          # DeltaSNR de los candidatos robustos descartados
    candidates: list[str]              # consenso A y B (descartados o en vigilancia)
    structure_p: float | None
    reason: str
    mad_threshold_db: float            # DeltaSNR equivalente al umbral z_MAD (para la figura)


def modified_z(values: pd.Series) -> pd.Series:
    """z robusto ``0.6745 (x - mediana) / MAD`` (ceros si MAD = 0)."""
    centered = values - values.median()
    mad = centered.abs().median()
    return centered * MAD_SCALE / mad if mad > 0 else centered * 0.0


def stratified_mahalanobis(scores: np.ndarray, strata: Sequence[str], min_size: int, seed: int) -> pd.DataFrame:
    """Distancia de Mahalanobis² robusta (MCD) y p-valor ``chi2`` por estrato; estratos pequeños no se evalúan."""
    strata = np.asarray(strata)
    md2 = np.full(len(strata), np.nan)
    for stratum in np.unique(strata):
        idx = np.where(strata == stratum)[0]
        if len(idx) < min_size:
            logger.info("Estrato '%s' (n=%d < %d): no se evalúa por Mahalanobis", stratum, len(idx), min_size)
            continue
        md2[idx] = MinCovDet(random_state=seed).fit(scores[idx]).mahalanobis(scores[idx])
    return pd.DataFrame({"mahalanobis_sq": md2, "mahalanobis_p": chi2.sf(md2, df=scores.shape[1])})


def structure_test(flagged: np.ndarray, strata: Sequence[str], n_simulations: int, seed: int) -> float:
    """Fisher r x c entre 'candidato / no candidato' y estrato (muestras evaluadas)."""
    table = pd.crosstab(pd.Series(flagged).map({True: "candidato", False: "resto"}), pd.Series(strata)).to_numpy()
    return r_fisher_test(table, n_simulations, seed)[0] if table.shape[0] == 2 and table.shape[1] > 1 else 1.0


def decide_outliers(delta_db: pd.Series, scores: np.ndarray, strata: Sequence[str], rules: dict[str, Any], seed: int,
                    n_simulations: int) -> OutlierDecision:
    """Aplica el consenso robusto (z_MAD y Mahalanobis estratificado) con test de aleatoriedad.

    Args:
        delta_db: ``DeltaSNR_i`` por muestra (índice = ``sample_id``).
        scores: Scores PC1..PCk globales (filas alineadas con ``delta_db``).
        strata: Etiqueta de estrato por muestra (``Clase|Centro``).
        rules: ``quality_control_eda.pca_snr.robust_outliers``.
    """
    z = modified_z(delta_db)
    maha = stratified_mahalanobis(scores, strata, rules["min_stratum_size"], seed)
    maha.index = delta_db.index
    n_eval = int(maha["mahalanobis_p"].notna().sum())
    p_adj = (maha["mahalanobis_p"] * max(n_eval, 1)).clip(upper=1.0)
    diag = pd.DataFrame({"stratum": np.asarray(strata), "delta_snr_db": delta_db, "z_mad": z, **maha, "mahalanobis_p_bonferroni": p_adj})
    diag["flag_z_mad"] = diag["z_mad"] > rules["mad_z_threshold"]
    diag["flag_mahalanobis"] = diag["mahalanobis_p_bonferroni"] < rules["mahalanobis_fwer"]
    diag["candidate"] = diag["flag_z_mad"] & diag["flag_mahalanobis"]
    candidates = diag.index[diag["candidate"]].tolist()
    mad_thr = float(delta_db.median() + rules["mad_z_threshold"] * (delta_db - delta_db.median()).abs().median() / MAD_SCALE)
    p_struct, remove = None, True
    if len(candidates) < rules["min_candidates_for_test"]:
        reason = f"{len(candidates)} candidatos (< {rules['min_candidates_for_test']}): aislados, sin test de estructura"
        remove = len(candidates) > 0
    else:
        evaluated = diag["mahalanobis_p"].notna().to_numpy()
        p_struct = structure_test(diag.loc[evaluated, "candidate"].to_numpy(), diag.loc[evaluated, "stratum"].to_numpy(), n_simulations, seed)
        remove = p_struct >= rules["randomness_alpha"]
        verdict = "reparto compatible con azar -> se descartan" if remove else "concentrados en estratos (no aleatorios) -> se RETIENEN"
        reason = f"{len(candidates)} candidatos; test de estructura por estrato p={p_struct:.2e} (alfa {rules['randomness_alpha']}): {verdict}"
    diag["removed"] = diag["candidate"] & remove
    removed_robust = diag.loc[diag["removed"], "delta_snr_db"]
    logger.info("Outliers: z_MAD>%.1f: %d | Mahalanobis Bonferroni<%.2f: %d (de %d evaluadas) | consenso: %d | %s | descartados: %d",
                rules["mad_z_threshold"], diag["flag_z_mad"].sum(), rules["mahalanobis_fwer"], diag["flag_mahalanobis"].sum(), n_eval,
                len(candidates), reason, diag["removed"].sum())
    return OutlierDecision(diag, removed_robust, candidates, p_struct, reason, mad_thr)
