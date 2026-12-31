"""Especificación estable del modelo mixto de PVCA a partir de la matriz de asociación y de la cobertura de celdas.

Dos causas de singularidad (varianza estimada en el borde 0) que no son ruido de muestreo sino falta de identificabilidad:

1. **Anidamiento / redundancia.** Si el factor ``B`` está completamente determinado por otro factor ``A``
   (``U(B|A) >= nested_threshold``, U de Theil), su intercepto aleatorio es una agrupación más gruesa de ``A`` y su
   varianza no se puede separar de la de ``A``. Se elimina ``B`` (nunca los factores protegidos: objetivo y centro).
2. **Interacción no identificable.** ``A:B`` solo es estimable si existe un bloque 2 x 2 de niveles con las cuatro celdas
   ``>= min_cell_size`` (dos niveles de ``A`` observados en dos niveles de ``B``); si no, sus celdas coinciden con las de
   los efectos principales y el componente cae sistemáticamente a 0.
"""

from __future__ import annotations

import itertools
import logging
from typing import Sequence

import pandas as pd

logger = logging.getLogger(__name__)


def interaction_identifiable(meta: pd.DataFrame, factor_a: str, factor_b: str, min_cell_size: int) -> tuple[bool, int]:
    """¿Hay un bloque 2 x 2 con todas las celdas >= ``min_cell_size``? Devuelve (resultado, celdas >= mínimo)."""
    table = pd.crosstab(meta[factor_a].astype(str), meta[factor_b].astype(str))
    big = table >= min_cell_size
    for rows in itertools.combinations(table.index, 2):
        for cols in itertools.combinations(table.columns, 2):
            if big.loc[list(rows), list(cols)].to_numpy().all():
                return True, int(big.to_numpy().sum())
    return False, int(big.to_numpy().sum())


def select_random_effects(terms: Sequence[str], theil_u: pd.DataFrame, meta: pd.DataFrame, protected: Sequence[str],
                          nested_threshold: float = 0.95, min_cell_size: int = 10) -> tuple[list[str], pd.DataFrame]:
    """Efectos aleatorios estables de PVCA y tabla de decisiones (``term``, ``kept``, ``reason``).

    Args:
        terms: Términos configurados (``"A"`` o ``"A:B"``).
        theil_u: Matriz ``U(fila | columna)`` de :func:`glioma.evaluation.association_matrix.association_matrices`.
        meta: Metadatos de la cohorte analizada (cobertura de celdas de las interacciones).
        protected: Factores que nunca se eliminan por anidamiento.
        nested_threshold: ``U(B|A)`` a partir del cual ``B`` se considera redundante dado ``A``.
        min_cell_size: Tamaño mínimo de celda para considerar identificable una interacción.
    """
    simple = [t for t in terms if ":" not in t]
    dropped: dict[str, str] = {}
    for term in simple:
        if term in protected:
            continue
        others = [a for a in simple if a != term and a not in dropped and a in theil_u.columns and term in theil_u.index]
        best = max(others, key=lambda a: theil_u.loc[term, a], default=None)
        if best is not None and theil_u.loc[term, best] >= nested_threshold:
            dropped[term] = f"determinado por '{best}': U({term}|{best})={theil_u.loc[term, best]:.2f} >= {nested_threshold}"
    rows = []
    for term in terms:
        if ":" in term:
            a, b = term.split(":")
            ok, n_big = interaction_identifiable(meta, a, b, min_cell_size)
            if not ok:
                dropped[term] = f"interacción no identificable: sin bloque 2x2 con celdas >= {min_cell_size} ({n_big} celdas grandes)"
            elif a in dropped or b in dropped:
                dropped[term] = f"depende de un factor eliminado ('{a if a in dropped else b}')"
        rows.append({"term": term, "kept": term not in dropped, "reason": dropped.get(term, "se conserva")})
    kept = [r["term"] for r in rows if r["kept"]]
    logger.info("Diseño PVCA: conserva %s | elimina %s", kept, {k: v for k, v in dropped.items()})
    return kept, pd.DataFrame(rows)
