"""Etiquetas de calidad de publicación para las figuras del EDA.

Los DataFrames, CSV y claves internas conservan los nombres técnicos (``Clase_Molecular``, ``Centro_Secuenciacion``...);
la traducción se aplica únicamente al dibujar. Los valores por defecto se definen aquí y pueden sobrescribirse (o ampliarse)
desde ``quality_control_eda.plot_labels`` en ``configs/config_rnaseq.yaml``::

    plot_labels:
      variables: {Centro_Secuenciacion: "Centro de secuenciación"}
      levels:    {Clase_Molecular: {IDH_WT: "IDH-WT"}}
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

CLASS_VARIABLE = "Clase_Molecular"

DEFAULT_VARIABLE_LABELS: dict[str, str] = {
    "Clase_Molecular": "Clase molecular",
    "Centro_Secuenciacion": "Centro de secuenciación",
    "TSS": "Sitio de origen del tejido (TSS)",
    "cohort_project": "Proyecto TCGA",
    "plate": "Placa de secuenciación",
    "Residual": "Residual",
}

DEFAULT_LEVEL_LABELS: dict[str, dict[str, str]] = {
    "Clase_Molecular": {"IDH_WT": "IDH-WT", "IDH_Mut_Codel": "IDH-Mut Codel", "IDH_Mut_Noncodel": "IDH-Mut Noncodel"},
}


def _merged(defaults: Mapping[str, Any], overrides: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Copia de ``defaults`` con ``overrides`` aplicados (los diccionarios anidados se fusionan clave a clave)."""
    out = {k: dict(v) if isinstance(v, Mapping) else v for k, v in defaults.items()}
    for key, value in (overrides or {}).items():
        out[key] = {**out.get(key, {}), **value} if isinstance(value, Mapping) else value
    return out


@dataclass(frozen=True)
class PlotLabels:
    """Mapa de nombres técnicos a etiquetas de publicación (variables y niveles de cada variable)."""

    variables: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_VARIABLE_LABELS))
    levels: Mapping[str, Mapping[str, str]] = field(default_factory=lambda: _merged(DEFAULT_LEVEL_LABELS, None))

    def var(self, name: str) -> str:
        """Etiqueta de una variable; sin entrada, el nombre técnico con ``_`` sustituido por espacios."""
        if name in self.variables:
            return self.variables[name]
        lowered = {k.lower(): v for k, v in self.variables.items()}
        return lowered.get(name.lower(), name.replace("_", " "))

    def term(self, term: str, sep: str = " × ") -> str:
        """Etiqueta de un término del modelo; la interacción ``A:B`` pasa a ``A × B``."""
        return sep.join(self.var(part) for part in term.split(":"))

    def level(self, variable: str, value: Any) -> str:
        """Etiqueta de un valor de ``variable``; sin entrada, el valor tal cual (como texto)."""
        return str(self.levels.get(variable, {}).get(str(value), value))

    @classmethod
    def from_config(cls, section: Optional[Mapping[str, Any]]) -> "PlotLabels":
        """Construye las etiquetas con los valores por defecto y las sobrescrituras de ``plot_labels`` (puede ser ``None``)."""
        section = section or {}
        return cls(_merged(DEFAULT_VARIABLE_LABELS, section.get("variables")), _merged(DEFAULT_LEVEL_LABELS, section.get("levels")))


DEFAULT_LABELS = PlotLabels()
