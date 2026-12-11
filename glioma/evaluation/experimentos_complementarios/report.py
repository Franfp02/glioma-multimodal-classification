"""Ensamblado del informe ``results/experimentos_complementarios.md`` (cabecera de procedencia, índice con tiempos y notas de alcance)."""

from __future__ import annotations

import datetime as dt
from typing import Mapping, Sequence

from glioma.evaluation.experimentos_complementarios.common import ExperimentContext

TITLES: Mapping[str, str] = {
    "1": "PVCA: análisis del residual y ANOVA de PC1", "2": "Rendimiento restringido a TCGA-LGG", "3": "Contrastes t corregidos de Nadeau-Bengio",
    "4a": "Línea base RNA cromosómica", "4b": "Línea base WSI (mean pooling)"}

SCOPE_NOTES = """## Alcance, procedencia y advertencias

* **Sin reentrenamiento pesado.** Solo se reutilizan particiones congeladas (`tournament_partitions.json`), tablas de los torneos, probabilidades
  *out-of-fold* de los ganadores, `final_test_patient_predictions.csv` y los artefactos congelados de 06a. Lo único que se ajusta aquí son modelos ligeros
  (regresiones logísticas sobre 4 o 1536 variables).
* **Conjunto de prueba independiente (N = 134).** Se verifica la suma de verificación SHA-256 de `patient_splits.csv` antes de leerlo. Los resultados de este
  conjunto en los experimentos 2, 4a y 4b son a posteriori y exploratorios: no se usan para ajustar, seleccionar ni sustituir ningún modelo definitivo. Los nuevos
  modelos (líneas base) se ajustan solo con la cohorte de desarrollo y el conjunto de prueba únicamente se proyecta.
* **Particiones.** Las 20 subdivisiones entrenamiento-validación (4 repeticiones de una validación cruzada de 5 particiones) son las congeladas del torneo;
  `n_1 ≈ 426`, `n_2 ≈ 106` por subdivisión.
* **Puente con R.** `glioma/utils/r_bridge.py` incluye `r_lmm_variance_matrix` y `r_orgdb_cytobands`. La función original `r_lmm_variance_components` no se ha
  modificado (su uso en `glioma/evaluation/pvca.py` queda como estaba) y su problema de disposición de la matriz se documenta en la sección 1.
* **Reproducibilidad.** `PYTHONHASHSEED=42`, `set_global_seed`, `OMP_NUM_THREADS=1` y particiones y semillas fijas; los intervalos proceden de un *bootstrap*
  estratificado de 2000 réplicas con la misma semilla.
"""


def header(ctx: ExperimentContext, split_sha: str) -> str:
    """Cabecera con fecha, tamaño de las cohortes y suma de verificación SHA-256 de la partición macro congelada."""
    counts = ctx.patients["split"].value_counts()
    return (f"# Experimentos complementarios\n\n"
            f"Generado: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} · semilla maestra {ctx.seed} · desarrollo {int(counts.get('train', 0))} "
            f"pacientes (532 limpios en las particiones) · conjunto de prueba independiente {int(counts.get('test', 0))} · SHA-256 de `patient_splits.csv`: `{split_sha}`\n")


def assemble(ctx: ExperimentContext, split_sha: str, sections: Mapping[str, str], timings: Mapping[str, float], failures: Mapping[str, str]) -> str:
    """Informe completo: cabecera, índice con estado y tiempos, notas de alcance y las secciones en el orden de los experimentos."""
    order: Sequence[str] = list(TITLES)
    index = ["| # | experimento | estado | tiempo (s) |", "|---|---|---|---|"]
    for key in order:
        state = "ejecutado" if key in sections else (f"ERROR: {failures[key]}" if key in failures else "no ejecutado")
        index.append(f"| {key} | {TITLES[key]} | {state} | {timings.get(key, float('nan')):.0f} |")
    body = "\n\n".join(sections[k] for k in order if k in sections)
    return "\n".join([header(ctx, split_sha), "## Índice", "", *index, "", SCOPE_NOTES, body, ""])
