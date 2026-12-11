"""Comprobaciones previas del pipeline WSI (solo lectura: no descarga, no escribe datos, no borra nada).

Cada comprobación devuelve ``(nivel, nombre, mensaje)`` con nivel ``OK`` | ``WARN`` | ``FAIL``. Solo ``FAIL`` impide
ejecutar. El espacio en disco es ``WARN`` (el descargador lo exige de nuevo antes de bajar cada lote).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable, Optional, Sequence

from glioma.data.wsi_batches import WSIBatch
from glioma.feature_extraction.nas_transfer import NASSettings, NASUnavailableError, check_nas_ready
from glioma.feature_extraction.trident_runner import TridentSettings

Check = tuple[str, str, str]
HF_REPO: str = "bioptimus/H-optimus-0"


def _hf_access(repo_id: str) -> Check:
    """Token de Hugging Face y acceso al repositorio restringido (caché local o petición HEAD de ``config.json``)."""
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url, try_to_load_from_cache
        from huggingface_hub.utils import get_token
    except ImportError:
        return "FAIL", "huggingface", "huggingface_hub no está instalado en el entorno"
    if isinstance(try_to_load_from_cache(repo_id, "config.json"), str):
        return "OK", "huggingface", f"{repo_id}: pesos en la caché local (no requiere red)"
    if not (os.environ.get("HF_TOKEN") or get_token()):
        return "FAIL", "huggingface", "sin token de Hugging Face (huggingface-cli login) y sin caché local del modelo"
    try:
        get_hf_file_metadata(hf_hub_url(repo_id, "config.json"), timeout=15)
    except Exception as exc:  # GatedRepoError, red, ...
        return "WARN", "huggingface", f"no se pudo confirmar el acceso a {repo_id}: {type(exc).__name__}"
    return "OK", "huggingface", f"acceso concedido a {repo_id}"


def run_preflight(batches: Sequence[WSIBatch], trident: TridentSettings, nas: NASSettings, slides_dir: Path,
                  method: str, disk_margin: float, project_root: Path,
                  hf_check: Optional[Callable[[str], Check]] = None) -> list[Check]:
    """Ejecuta todas las comprobaciones y devuelve la lista de resultados."""
    checks: list[Check] = []
    checks.append(("OK", "trident", str(trident.script)) if trident.script.is_file()
                  else ("FAIL", "trident", f"no existe {trident.script}"))
    try:
        import openslide
        checks.append(("OK", "openslide", f"OpenSlide {openslide.__version__}"))
    except ImportError:
        checks.append(("FAIL", "openslide", "openslide-python no está instalado en el entorno"))
    if method == "gdc-client":
        binary = shutil.which("gdc-client")
        checks.append(("OK", "gdc-client", binary) if binary else
                      ("FAIL", "gdc-client", "no está en el PATH (activa bio_multimodal_env o usa --method http)"))
    checks.append(("OK", "gpu", f"GPU {trident.gpu}") if trident.gpu >= 0 else ("WARN", "gpu", "sin GPU: Trident irá en CPU"))
    checks.append((hf_check or _hf_access)(HF_REPO))
    if not nas.enabled:
        checks.append(("WARN", "nas", "desactivado: los .svs se borran SIN copia en NAS; los embeddings (.h5 y .npy) "
                                      "locales serán la única copia (--nas o pipeline.nas.enabled para activarlo)"))
    else:
        try:
            warnings = check_nas_ready(nas.root, project_root)
            checks += [("WARN", "nas", w) for w in warnings] or [("OK", "nas", f"{nas.root} escribible")]
        except NASUnavailableError as exc:
            checks.append(("FAIL", "nas", str(exc)))
    probe = Path(slides_dir) if Path(slides_dir).exists() else project_root
    free, largest = shutil.disk_usage(probe).free, max((b.total_bytes for b in batches), default=0)
    need = int(largest * (1 + disk_margin))
    checks.append(("OK" if free >= need else "WARN", "disco",
                   f"libre {free / 1e9:.1f} GB | lote mayor {largest / 1e9:.1f} GB (con margen {need / 1e9:.1f} GB)"))
    return checks
