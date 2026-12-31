"""Descarga verificada (MD5), paralela y reanudable de archivos de acceso abierto de GDC (RNA-Seq, WSI, ...).

``GDCDownloader`` no conoce la modalidad: recibe un manifiesto GDC (``id, filename, md5, size, state``) como
``DataFrame`` o ruta y descarga solo lo que falta. La modalidad solo cambia la carpeta de destino y, opcionalmente,
``download.transfer`` de ``config_<modalidad>.yaml`` (:meth:`TransferSettings.from_config`).

Garantías:

    * Salida solo bajo ``out_dir`` con la estructura de ``gdc-client``: ``<out_dir>/<file_id>/<filename>``.
    * ``method="gdc-client"`` (por defecto) exige el binario en el ``PATH`` del entorno activo y le pasa un
      manifiesto temporal solo de lo pendiente; ``method="http"`` usa la API HTTP sin necesitar el binario.
    * Nunca se confía en la herramienta: tras ``gdc-client`` se re-verifica por MD5 (solo lo que estaba pendiente) y
      lo que falte o esté corrupto se reintenta por HTTP.
    * HTTP atómico: ``<filename>.part`` renombrado únicamente si coinciden MD5 y tamaño. Reanudable: un ``.part`` tras un
      corte de red se continúa con ``Range`` (GDC responde 206; si no, se reinicia); un ``.part`` corrupto se descarta.
    * Idempotente: los archivos ya verificados se omiten. Comprobación de espacio libre antes de descargar.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from glioma.data.gdc_manifest import read_gdc_manifest, write_gdc_manifest
from glioma.utils.config import load_config

logger = logging.getLogger(__name__)

STATUS_OK: str = "verificado"
STATUS_MISSING: str = "ausente"
STATUS_BAD: str = "md5_incorrecto"
GDC_CLIENT_BINARY: str = "gdc-client"
METHODS: tuple[str, ...] = ("gdc-client", "http")
PROGRESS_LOG_SECONDS: float = 30.0
PENDING_MANIFEST_NAME: str = ".pending_manifest.txt"


class InsufficientDiskSpaceError(OSError):
    """No hay espacio libre suficiente en el destino para el volumen pendiente."""


class GDCClientNotFoundError(FileNotFoundError):
    """``gdc-client`` no está en el ``PATH`` del entorno activo."""


@dataclass(frozen=True)
class TransferSettings:
    """Parámetros de transferencia (valores por defecto y sección ``download.transfer`` de ``config_<modalidad>.yaml``)."""

    method: str = "gdc-client"
    n_workers: int = 4
    max_attempts: int = 5
    backoff_seconds: float = 2.0
    chunk_size_bytes: int = 1 << 20
    timeout_seconds: int = 120
    disk_safety_margin: float = 0.05  # fracción extra de espacio libre exigida sobre lo pendiente

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method={self.method!r}; opciones: {METHODS}")
        if self.n_workers < 1 or self.max_attempts < 1 or self.disk_safety_margin < 0:
            raise ValueError("n_workers y max_attempts deben ser >= 1 y disk_safety_margin >= 0")

    @classmethod
    def from_config(cls, method: Optional[str] = None, n_workers: Optional[int] = None,
                    modality: str = "rnaseq") -> "TransferSettings":
        """Defaults del dataclass < ``download.transfer`` de ``config_<modality>.yaml`` < argumentos explícitos."""
        values = dict(load_config(modality).get("download", {}).get("transfer", {}) or {})
        values.update({k: v for k, v in (("method", method), ("n_workers", n_workers)) if v is not None})
        return cls(**values)


def md5_of(path: Path, chunk_size: int = 1 << 20) -> str:
    """MD5 hexadecimal de un archivo (lectura por bloques)."""
    return _feed(hashlib.md5(), path, chunk_size).hexdigest()


def _feed(digest: Any, path: Path, chunk_size: int) -> Any:
    """Alimenta ``digest`` con el contenido de ``path`` por bloques y lo devuelve."""
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest


def expected_path(out_dir: Path, file_id: str, filename: str) -> Path:
    """Ruta local de un archivo (misma estructura que ``gdc-client``): ``<out_dir>/<file_id>/<filename>``."""
    return Path(out_dir) / file_id / filename


class GDCDownloader:
    """Descarga y verifica los archivos de un manifiesto GDC (agnóstico a la modalidad).

    Args:
        out_dir: Carpeta de destino (única donde se escribe).
        settings: Parámetros de transferencia (por defecto, los de ``config_rnaseq.yaml``).
        endpoint: URL base de la API de GDC (por defecto ``tcga_download.gdc_api_endpoint``).
        session_factory: Función que crea las sesiones HTTP (inyectable en pruebas).
        sleep: Función de espera entre reintentos (inyectable en pruebas).
    """

    def __init__(self, out_dir: Path, settings: Optional[TransferSettings] = None, endpoint: Optional[str] = None,
                 session_factory: Optional[Callable[[], Any]] = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.out_dir = Path(out_dir)
        self.settings = settings or TransferSettings.from_config()
        cfg = load_config("global")["tcga_download"]
        self.data_url = (endpoint or cfg["gdc_api_endpoint"]).rstrip("/") + "/data"
        self.manifest_columns: list[str] = list(cfg["manifest_columns"])
        self._session_factory = session_factory or self._default_session
        self._sleep = sleep
        self._local = threading.local()
        self._binary: Optional[Path] = None

    # ------------------------------------------------------------------ utilidades
    def _default_session(self) -> requests.Session:
        retry = Retry(total=self.settings.max_attempts, backoff_factor=1.0, allowed_methods=frozenset({"GET"}),
                      status_forcelist=(429, 500, 502, 503, 504))
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=retry))
        return session

    def _session(self) -> Any:
        """Una sesión HTTP por hilo (``requests.Session`` no está pensada para compartirse entre hilos)."""
        if not hasattr(self._local, "session"):
            self._local.session = self._session_factory()
        return self._local.session

    def resolve_method(self) -> str:
        """Método efectivo (``gdc-client`` o ``http``); con ``gdc-client`` comprueba que esté en el ``PATH``.

        Raises:
            GDCClientNotFoundError: Si ``method="gdc-client"`` y ``shutil.which("gdc-client")`` no lo encuentra.
        """
        if self.settings.method == "gdc-client":
            binary = shutil.which(GDC_CLIENT_BINARY)
            if binary is None:
                raise GDCClientNotFoundError(
                    "No se encuentra 'gdc-client' en el PATH del entorno activo. Activa el entorno con "
                    "'conda activate bio_multimodal_env' o instálalo con: "
                    "conda install -n bio_multimodal_env -c conda-forge -c bioconda \"gdc-client>=2.4.0\"")
            self._binary = Path(binary)
        return self.settings.method

    def _as_frame(self, manifest: Union[pd.DataFrame, Path, str]) -> pd.DataFrame:
        """Manifiesto como ``DataFrame`` válido (columnas oficiales, ``id`` único, ``size`` entero)."""
        if not isinstance(manifest, pd.DataFrame):
            return read_gdc_manifest(Path(manifest), self.manifest_columns)
        missing = [c for c in self.manifest_columns if c not in manifest.columns]
        if missing or manifest["id"].duplicated().any():
            raise ValueError(f"Manifiesto inválido: faltan {missing} o hay 'id' duplicados")
        return manifest.assign(size=manifest["size"].astype("int64")).reset_index(drop=True)

    # ------------------------------------------------------------------ estado local
    def local_status(self, manifest: pd.DataFrame) -> pd.DataFrame:
        """Estado de cada archivo (``verificado`` | ``ausente`` | ``md5_incorrecto``) comparando MD5 en disco.

        Devuelve el manifiesto recibido (todas sus columnas) más la columna ``status``.
        """
        def check(row: tuple[str, str, str]) -> str:
            path = expected_path(self.out_dir, row[0], row[1])
            if not path.is_file():
                return STATUS_MISSING
            return STATUS_OK if md5_of(path, self.settings.chunk_size_bytes) == row[2] else STATUS_BAD

        rows = list(zip(manifest["id"], manifest["filename"], manifest["md5"]))
        with ThreadPoolExecutor(max_workers=self.settings.n_workers) as pool:
            status = list(pool.map(check, rows))
        return manifest.reset_index(drop=True).assign(status=status)

    def _refresh(self, status: pd.DataFrame) -> pd.DataFrame:
        """Re-verifica por MD5 solo las filas aún no verificadas (no relee cientos de GB ya comprobados)."""
        todo = status["status"] != STATUS_OK
        if todo.any():
            status.loc[todo, "status"] = self.local_status(status[todo].drop(columns="status"))["status"].to_numpy()
        return status

    def _check_free_space(self, pending: pd.DataFrame) -> None:
        """Exige espacio libre >= pendiente x (1 + margen).

        Raises:
            InsufficientDiskSpaceError: Si no cabe (la descarga es reanudable: libera espacio y repite).
        """
        pending_bytes = int(pending["size"].sum())
        needed, free = int(pending_bytes * (1 + self.settings.disk_safety_margin)), shutil.disk_usage(self.out_dir).free
        logger.info("Espacio en disco: pendiente %.1f GB (con margen %.1f GB) | libre %.1f GB", pending_bytes / 1e9,
                    needed / 1e9, free / 1e9)
        if free < needed:
            raise InsufficientDiskSpaceError(
                f"Espacio insuficiente en {self.out_dir}: se necesitan {needed / 1e9:.1f} GB y hay {free / 1e9:.1f} GB "
                "libres. Libera espacio (p. ej. elimina el lote anterior ya procesado) y repite: es reanudable.")

    # ------------------------------------------------------------------ descarga
    def download(self, manifest: Union[pd.DataFrame, Path, str]) -> pd.DataFrame:
        """Descarga todo lo que falte del manifiesto y devuelve el estado final verificado por MD5.

        Args:
            manifest: ``DataFrame`` o ruta de un manifiesto GDC de 5 columnas (p. ej. 1 muestra por paciente o un
                lote WSI). Puede traer columnas extra (``patient_id``...), que se conservan en el resultado.

        Raises:
            InsufficientDiskSpaceError: Si el volumen pendiente no cabe en disco.
            GDCClientNotFoundError: Si ``method="gdc-client"`` y el binario no está en el ``PATH``.
        """
        frame = self._as_frame(manifest)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        status = self.local_status(frame)
        pending = status[status["status"] != STATUS_OK]
        logger.info("Manifiesto: %d archivos | ya verificados: %d | pendientes: %d", len(status),
                    len(status) - len(pending), len(pending))
        if pending.empty:
            return status
        self._check_free_space(pending)
        if self.resolve_method() == "gdc-client":
            for row in pending[pending["status"] == STATUS_BAD].itertuples():  # no dejar corruptos que gdc-client omita
                expected_path(self.out_dir, row.id, row.filename).unlink(missing_ok=True)
            self._run_gdc_client(pending)
            status = self._refresh(status)
            pending = status[status["status"] != STATUS_OK]
            if len(pending):
                logger.warning("gdc-client dejó %d archivos sin verificar: reintento por HTTP", len(pending))
        if len(pending):
            failed = self._http_batch(pending)
            status.loc[status["id"].isin(set(pending["id"]) - set(failed)), "status"] = STATUS_OK  # MD5 ya verificado
            status = self._refresh(status)
        return status

    def _run_gdc_client(self, pending: pd.DataFrame) -> None:
        """``gdc-client download`` con un manifiesto temporal solo de lo pendiente (cwd = ``out_dir``).

        La salida se lee en streaming (log cada ``PROGRESS_LOG_SECONDS``); si se interrumpe, se termina el proceso.
        """
        manifest_path = write_gdc_manifest(pending, self.manifest_columns, self.out_dir / PENDING_MANIFEST_NAME)
        command = [str(self._binary), "download", "-m", str(manifest_path.resolve()), "-d", str(self.out_dir.resolve()),
                   "-n", str(self.settings.n_workers), "--retry-amount", str(self.settings.max_attempts)]
        logger.info("Ejecutando (%d archivos): %s", len(pending), " ".join(command))
        tail: deque[str] = deque(maxlen=15)
        last_log, code = 0.0, None
        try:
            with subprocess.Popen(command, cwd=self.out_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, bufsize=1) as proc:
                try:
                    for line in proc.stdout or []:
                        if line.strip():
                            tail.append(line.strip())
                            if time.monotonic() - last_log >= PROGRESS_LOG_SECONDS:
                                last_log = time.monotonic()
                                logger.info("gdc-client: %s", tail[-1])
                except BaseException:
                    proc.terminate()
                    raise
            code = proc.returncode
        except OSError as exc:
            logger.error("No se pudo ejecutar gdc-client: %s", exc)
        finally:
            manifest_path.unlink(missing_ok=True)
        level = logging.INFO if code == 0 else logging.WARNING
        logger.log(level, "gdc-client terminó con código %s. Últimas líneas: %s", code, " | ".join(list(tail)[-3:]))

    def _http_batch(self, pending: pd.DataFrame) -> list[str]:
        """Descarga HTTP en paralelo; los fallos se registran (no detienen la ejecución). Devuelve los ``id`` fallidos."""
        def fetch(row: Any) -> Optional[str]:
            try:
                self._http_fetch(row.id, row.filename, row.md5, int(row.size))
                return None
            except RuntimeError as exc:
                logger.error("%s", exc)
                return row.id

        logger.info("Descarga HTTP (%s): %d archivos, %d hilos", self.data_url, len(pending), self.settings.n_workers)
        with ThreadPoolExecutor(max_workers=self.settings.n_workers) as pool:
            failed = [fid for fid in pool.map(fetch, pending.itertuples()) if fid]
        logger.info("Descarga HTTP terminada: %d correctos, %d fallidos", len(pending) - len(failed), len(failed))
        return failed

    def _http_fetch(self, file_id: str, filename: str, md5: str, size: int) -> None:
        """``GET /data/<file_id>`` a ``.part`` (reanudable); solo se renombra si MD5 y tamaño coinciden.

        Un fallo de red conserva el ``.part`` (también tras agotar reintentos: la siguiente ejecución lo continúa con
        ``Range``); un fallo de integridad o de disco lo borra, así que nunca queda en disco un ``.part`` corrupto.

        Raises:
            RuntimeError: Si se agotan los reintentos.
        """
        dest = expected_path(self.out_dir, file_id, filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        error = "sin intentos"
        for attempt in range(1, self.settings.max_attempts + 1):
            try:
                self._stream_to_part(file_id, part, md5, size)
                part.replace(dest)
                return
            except requests.RequestException as exc:  # red/HTTP: el .part parcial es válido para reanudar
                error = f"{type(exc).__name__}: {exc}"
            except OSError as exc:  # MD5/tamaño incorrecto, 416 o disco: descartar el .part
                error = f"{type(exc).__name__}: {exc}"
                part.unlink(missing_ok=True)
            logger.warning("%s intento %d/%d: %s", file_id, attempt, self.settings.max_attempts, error)
            if attempt < self.settings.max_attempts:
                self._sleep(self.settings.backoff_seconds * 2 ** (attempt - 1))
        raise RuntimeError(f"{file_id}: descarga fallida tras {self.settings.max_attempts} intentos ({error})")

    def _stream_to_part(self, file_id: str, part: Path, md5: str, size: int) -> None:
        """Un intento: continúa ``part`` con ``Range`` si existe (o empieza de cero) y verifica MD5 y tamaño."""
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:  # no es un prefijo reanudable
            part.unlink(missing_ok=True)
            offset = 0
        digest = _feed(hashlib.md5(), part, self.settings.chunk_size_bytes) if offset else hashlib.md5()
        kwargs: dict[str, Any] = {"headers": {"Range": f"bytes={offset}-"}} if offset else {}
        with self._session().get(f"{self.data_url}/{file_id}", stream=True, timeout=self.settings.timeout_seconds,
                                 **kwargs) as response:
            if response.status_code == 416:
                raise OSError("416 rango no satisfacible: .part inválido")
            response.raise_for_status()
            resumed = offset > 0 and response.status_code == 206
            if offset and not resumed:  # el servidor ignoró Range: reiniciar desde cero
                digest, offset = hashlib.md5(), 0
            elif resumed:
                logger.info("%s: reanudando en %.1f MB", file_id, offset / 1e6)
            with part.open("ab" if resumed else "wb") as handle:
                for chunk in response.iter_content(chunk_size=self.settings.chunk_size_bytes):
                    handle.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != md5:
            raise OSError(f"MD5 {digest.hexdigest()} != esperado {md5}")
        if part.stat().st_size != size:
            raise OSError(f"tamaño {part.stat().st_size} != esperado {size}")
