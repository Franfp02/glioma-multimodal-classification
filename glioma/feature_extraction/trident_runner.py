"""Lanzador del CLI oficial de Trident (``run_batch_of_slides.py``) con los parámetros de ``config_wsi.yaml``.

Se ejecuta como SUBPROCESO: un fallo de CUDA/memoria no interrumpe el proceso coordinador y la VRAM se libera entre lotes. Parámetros
(``trident_processing`` y ``feature_extraction``): segmentador ``hest``, 20x, parches 224 px, solapamiento 0,
``min_tissue_proportion`` 0.5 y codificador ``hoptimus0`` (``bioptimus/H-optimus-0``, 1536 dimensiones). El CLI trae por defecto
``patch_size=512`` y ``min_tissue_proportion=0``: aquí siempre se pasan explícitos. La GPU se pasa con ``--gpus``
(``--gpu`` está deprecado en el CLI); ``-1`` = CPU.

Las láminas se entregan con ``--custom_list_of_wsis`` (CSV con columna ``wsi`` de rutas relativas a ``--wsi_dir``:
``<file_id>/<filename>``, estructura de ``gdc-client``), porque ``--wsi_dir`` solo lista el primer nivel.

Campos solo informativos de ``config_wsi.yaml`` (no se leen ni se pasan a Trident, que los fija internamente; ver
``INFORMATIONAL_CONFIG`` y ``check_informational_config``):

* ``trident_processing.segmentation.seg_mag``: el CLI no tiene flag; ``HESTSegmenter`` fija ``target_mag = 10``
  (1.0 µm/px, ventanas de 512 px). La máscara se vectoriza y sus contornos se reescalan al nivel 0.
* ``feature_extraction.transform`` (media/desviación/interpolación): la transformación de H-optimus-0 está centralizada en
  ``HOptimus0InferenceEncoder`` (``Resize(224)`` + ``ToTensor`` + ``Normalize``); no es configurable desde el CLI.

Resolución efectiva del parcheado: Trident calcula el factor con la magnificación CUANTIZADA del MPP
(``mag = 40`` si MPP < 0.3; ``20`` si 0.3 <= MPP < 0.6), no con el MPP real. Una lámina de 40x (~0.25 µm/px) se lee
en el nivel 0 con parches de 448 px que se reescalan a 224 px (``PIL.resize``, bicúbico); una de 20x se usa sin
reescalar (p. ej. 0.46 µm/px). Esta diferencia queda registrada en los metadatos de cada lámina.

Salida en ``<job_dir>`` (un ``job_dir`` por lote; ``<slide>`` = nombre del ``.svs`` sin extensión)::

    <job_dir>/
    ├── slide_list.csv                      # lista de láminas (este módulo)
    ├── thumbnails/<slide>.jpg              # miniatura (<= 1000 px)
    ├── contours/<slide>.jpg                # miniatura con los contornos de HEST
    ├── contours_geojson/<slide>.geojson    # polígonos de tejido en píxeles del nivel 0
    ├── _config_segmentation.json
    ├── _logs_segmentation.txt
    ├── wsi_states/<slide>__<hash>.json     # estado y errores por lámina
    ├── runs/<run_id>.json                  # manifiesto de cada ejecución del CLI
    ├── summary.md                          # resumen del job
    └── <coords_dir>/                       # p. ej. 20x_224px_0px_overlap
        ├── _config_coords.json
        ├── _logs_coords.txt
        ├── visualization/<slide>.jpg       # parches sobre la miniatura
        ├── patches/<slide>_patches.h5      # ``coords`` [N,2] int64 (+ atributos)
        ├── _config_feats_hoptimus0.json
        ├── _logs_feats_hoptimus0.txt
        └── features_hoptimus0/<slide>.h5   # ``features`` [N,1536] y ``coords`` [N,2]

Atributos de ``coords``: ``patch_size``, ``patch_size_level0``, ``level0_magnification``, ``target_magnification``,
``overlap``, ``name``, ``savetodir``, ``level0_width``, ``level0_height``; de ``features``: ``name``, ``savetodir``,
``encoder``. Durante la ejecución existen ``.lock`` transitorios. K_n = ``len(coords)``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

from glioma.utils.config import ROOT_DIR, load_config
from glioma.utils.efficiency_tracker import report_external_vram
from glioma.utils.gpu_monitor import GpuMemorySampler

logger = logging.getLogger(__name__)

Runner = Callable[[Sequence[str], Path], int]

# Valores que Trident fija internamente y que el YAML solo DOCUMENTA (``config_wsi.yaml``): no se pasan al CLI.
INFORMATIONAL_CONFIG: dict[str, object] = {
    "trident_processing.segmentation.seg_mag": 10,  # HESTSegmenter.target_mag
    "feature_extraction.transform.mean": (0.707223, 0.578729, 0.703617),  # HOptimus0InferenceEncoder
    "feature_extraction.transform.std": (0.211883, 0.230117, 0.177517),
}


def check_informational_config(cfg: dict) -> list[str]:
    """Avisos si los campos informativos del YAML difieren de lo que Trident fija internamente (no se aplican nunca)."""
    warnings: list[str] = []
    for dotted, fixed in INFORMATIONAL_CONFIG.items():
        node: object = cfg
        for key in dotted.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        declared = tuple(node) if isinstance(node, (list, tuple)) else node
        if declared is not None and declared != fixed:
            warnings.append(f"{dotted}={declared!r} es solo informativo y difiere de lo que Trident fija ({fixed!r})")
    return warnings


@dataclass(frozen=True)
class TridentSettings:
    """Parámetros de Trident (``config_wsi.yaml``); ``gpu=-1`` es CPU.

    No incluye ``segmentation.seg_mag`` ni ``feature_extraction.transform``: son informativos (Trident los fija).
    """

    script: Path
    segmenter: str
    mag: float
    patch_size: int
    overlap: int
    min_tissue_proportion: float
    patch_encoder: str
    seg_batch_size: int
    feat_batch_size: int
    gpu: int
    skip_errors: bool
    wsi_ext: tuple[str, ...]
    holes_are_tissue: bool = True

    @classmethod
    def from_config(cls, root: Path = ROOT_DIR, device: Optional[str] = None) -> "TridentSettings":
        """Lee ``trident_processing`` y ``feature_extraction``; ``device`` sobrescribe ``trident_processing.device``."""
        cfg = load_config("wsi")
        for message in check_informational_config(cfg):
            logger.warning(message)
        tp, patching = cfg["trident_processing"], cfg["trident_processing"]["patching"]
        return cls(script=Path(root) / tp["cli_script"], segmenter=tp["segmentation"]["model"],
                   mag=float(patching["target_magnification"]), patch_size=int(patching["patch_size"]),
                   overlap=int(patching["overlap"]), min_tissue_proportion=float(patching["min_tissue_proportion"]),
                   patch_encoder=cfg["feature_extraction"]["model_name"],
                   seg_batch_size=int(tp["segmentation_batch_size"]),
                   feat_batch_size=int(cfg["feature_extraction"]["extraction_batch_size"]),
                   gpu=device_to_gpu(device or tp["device"]), skip_errors=bool(tp["skip_errors"]),
                   wsi_ext=tuple(tp["wsi_extensions"]), holes_are_tissue=bool(tp["segmentation"]["holes_are_tissue"]))

    @property
    def coords_dir(self) -> str:
        """Subcarpeta de parches de Trident: ``20x_224px_0px_overlap``."""
        return f"{self.mag:g}x_{self.patch_size}px_{self.overlap}px_overlap"

    @property
    def features_subdir(self) -> str:
        """Subcarpeta de embeddings: ``features_hoptimus0``."""
        return f"features_{self.patch_encoder}"


def device_to_gpu(device: str) -> int:
    """``"auto"`` devuelve la GPU 0 si hay CUDA (si no, -1), ``"cuda:N"`` devuelve N y ``"cpu"`` devuelve -1."""
    if device == "auto":
        import torch
        return 0 if torch.cuda.is_available() else -1
    if device == "cpu":
        return -1
    if device.startswith("cuda"):
        return int(device.split(":")[1]) if ":" in device else 0
    raise ValueError(f"device={device!r} no reconocido (auto | cpu | cuda[:N])")


def expected_feature_path(settings: TridentSettings, job_dir: Path, slide_id: str) -> Path:
    """Ruta del ``.h5`` de embeddings que Trident debe generar para ``slide_id``."""
    return Path(job_dir) / settings.coords_dir / settings.features_subdir / f"{slide_id}.h5"


def write_slide_list(rel_paths: Sequence[str], csv_path: Path) -> Path:
    """CSV de una columna ``wsi`` (rutas relativas a ``--wsi_dir``) para ``--custom_list_of_wsis``."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"wsi": list(rel_paths)}).to_csv(csv_path, index=False)
    return csv_path


TASKS: tuple[str, ...] = ("all", "seg", "coords", "feat")


def build_command(settings: TridentSettings, wsi_dir: Path, job_dir: Path, list_csv: Path,
                  python: str = sys.executable, task: str = "all", coords_dir: Optional[str] = None) -> list[str]:
    """Línea de comandos de ``run_batch_of_slides.py`` (por defecto ``--task all``: segmentación, parches y embeddings).

    Args:
        task: ``all`` | ``seg`` | ``coords`` | ``feat``. Las tareas sueltas permiten intercalar un paso propio (p. ej. recortar las
            coordenadas a un ROI antes de extraer los embeddings).
        coords_dir: Subcarpeta de parches que lee ``--task feat``/``coords`` (por defecto ``settings.coords_dir``); permite apuntar a unas
            coordenadas propias dentro del mismo ``job_dir``.
    """
    if task not in TASKS:
        raise ValueError(f"task={task!r} no válido; opciones {TASKS}")
    command = [python, str(settings.script), "--task", task, "--wsi_dir", str(wsi_dir), "--job_dir", str(job_dir),
               "--custom_list_of_wsis", str(list_csv), "--wsi_ext", *settings.wsi_ext,
               "--segmenter", settings.segmenter, "--mag", f"{settings.mag:g}", "--patch_size", str(settings.patch_size),
               "--overlap", str(settings.overlap), "--min_tissue_proportion", f"{settings.min_tissue_proportion:g}",
               "--patch_encoder", settings.patch_encoder, "--seg_batch_size", str(settings.seg_batch_size),
               "--feat_batch_size", str(settings.feat_batch_size), "--gpus", str(settings.gpu)]
    if coords_dir is not None:
        command += ["--coords_dir", coords_dir]
    if settings.skip_errors:
        command.append("--skip_errors")
    if not settings.holes_are_tissue:
        command.append("--remove_holes")
    return command


def subprocess_runner(command: Sequence[str], log_path: Path, sampler_interval: float = 2.0) -> int:
    """Ejecuta ``command`` redirigiendo stdout+stderr a ``log_path`` (``tail -f`` para seguir el progreso).

    Mientras corre, muestrea la VRAM del subproceso y sus descendientes (NVML / ``nvidia-smi``) y registra el pico
    en el log, en el logger y en el tracker de eficiencia activo (``report_external_vram``). Sin GPU/driver el pico
    queda sin registrar, sin afectar al código de salida.
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {' '.join(command)}\n")
        log.flush()
        try:
            proc = subprocess.Popen(list(command), stdout=log, stderr=subprocess.STDOUT, env=env)
        except OSError as exc:
            log.write(f"No se pudo lanzar Trident: {exc}\n")
            return 127
        with GpuMemorySampler(proc.pid, interval=sampler_interval) as sampler:
            code = proc.wait()
        if sampler.peak_mb is not None:
            log.write(f"# VRAM pico del subproceso (NVML): {sampler.peak_mb:.0f} MB\n")
            logger.info("Trident: VRAM pico del subproceso %.0f MB (contexto CUDA + caché)", sampler.peak_mb)
            report_external_vram(sampler.peak_mb)
        return code


def run_trident(settings: TridentSettings, wsi_dir: Path, job_dir: Path, rel_paths: Sequence[str], log_path: Path,
                runner: Optional[Runner] = None, task: str = "all", coords_dir: Optional[str] = None) -> int:
    """Procesa ``rel_paths`` con Trident y devuelve el código de salida del CLI (0 = sin errores).

    Trident omite por sí solo las láminas ya completadas (reanudable). El llamador debe verificar los ``.h5`` generados
    lámina a lámina: con ``skip_errors`` un código 0 no garantiza que todas tengan salida. ``task`` y ``coords_dir`` se pasan a
    :func:`build_command`.
    """
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    list_csv = write_slide_list(rel_paths, job_dir / "slide_list.csv")
    command = build_command(settings, wsi_dir, job_dir, list_csv, task=task, coords_dir=coords_dir)
    logger.info("Trident (%s): %d láminas | job_dir=%s | log=%s", task, len(rel_paths), job_dir, log_path)
    code = (runner or subprocess_runner)(command, log_path)
    logger.log(logging.INFO if code == 0 else logging.WARNING, "Trident terminó con código %s", code)
    return code
