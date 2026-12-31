"""Cliente mínimo de la API REST de GDC (https://api.gdc.cancer.gov/).

Solo consulta metadatos ligeros de ``/cases`` y ``/files`` (peticiones POST con filtros JSON,
paginadas). No descarga ficheros de datos (el endpoint ``/data`` queda fuera de este cliente).
"""

from __future__ import annotations

from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from glioma.utils.config import load_config

Filter = dict[str, Any]
ALLOWED_ENDPOINTS: frozenset[str] = frozenset({"cases", "files"})


def f_eq(field: str, value: Any) -> Filter:
    """Filtro GDC ``field == value``."""
    return {"op": "=", "content": {"field": field, "value": value}}


def f_in(field: str, values: list[Any]) -> Filter:
    """Filtro GDC ``field in values``."""
    return {"op": "in", "content": {"field": field, "value": list(values)}}


def f_and(*filters: Filter) -> Filter:
    """Conjunción de filtros GDC."""
    return {"op": "and", "content": list(filters)}


class GDCClient:
    """Sesión HTTP con reintentos (429/5xx, backoff exponencial) para la API de GDC.

    Args:
        endpoint: URL base; por defecto ``tcga_download.gdc_api_endpoint`` de la config global.
        timeout: Timeout (s) por petición; por defecto ``tcga_download.request.timeout_seconds``.
        page_size: Tamaño de página; por defecto ``tcga_download.request.page_size``.
        max_retries: Reintentos; por defecto ``tcga_download.request.max_retries``.
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        timeout: Optional[int] = None,
        page_size: Optional[int] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        cfg = load_config("global")["tcga_download"]
        self.endpoint = (endpoint or cfg["gdc_api_endpoint"]).rstrip("/")
        self.timeout = timeout or cfg["request"]["timeout_seconds"]
        self.page_size = page_size or cfg["request"]["page_size"]
        retry = Retry(
            total=max_retries or cfg["request"]["max_retries"],
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "POST"}),
        )
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    def status(self) -> dict[str, Any]:
        """Estado de la API (incluye ``data_release``, clave de trazabilidad)."""
        response = self.session.get(f"{self.endpoint}/status", timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def query(self, endpoint: str, filters: Filter, fields: list[str], sort: str) -> list[dict[str, Any]]:
        """Ejecuta una consulta paginada y devuelve todos los ``hits``.

        Args:
            endpoint: ``"cases"`` o ``"files"``.
            filters: Filtro GDC (ver :func:`f_and`, :func:`f_eq`, :func:`f_in`).
            fields: Campos a devolver.
            sort: Campo de ordenación (paginación estable y resultados deterministas).

        Returns:
            Lista de ``hits`` (diccionarios anidados tal como los devuelve GDC).

        Raises:
            ValueError: Si ``endpoint`` no es ``cases`` ni ``files``.
            RuntimeError: Si el número de hits recuperados no coincide con el total de GDC.
        """
        if endpoint not in ALLOWED_ENDPOINTS:
            raise ValueError(f"Endpoint no permitido: {endpoint!r}. Solo {sorted(ALLOWED_ENDPOINTS)}.")
        hits: list[dict[str, Any]] = []
        total = None
        while total is None or len(hits) < total:
            body = {
                "filters": filters,
                "fields": ",".join(fields),
                "size": self.page_size,
                "from": len(hits),
                "sort": sort,
                "format": "JSON",
            }
            response = self.session.post(f"{self.endpoint}/{endpoint}", json=body, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()["data"]
            total = data["pagination"]["total"]
            if not data["hits"]:
                break
            hits.extend(data["hits"])
        if len(hits) != total:
            raise RuntimeError(f"/{endpoint}: recuperados {len(hits)} hits de {total} esperados")
        return hits
