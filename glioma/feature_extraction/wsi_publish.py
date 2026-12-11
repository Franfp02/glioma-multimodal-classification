"""Informes del pipeline WSI y publicación en el NAS (opcional): tablas, resumen y volcado diferido de lo ya procesado.

``write_reports`` es independiente del NAS (siempre se ejecuta). ``publish_tables`` y ``sync_existing_to_nas`` solo se
usan con ``ctx.nas.enabled`` y comprueban siempre que el NAS existe antes de escribir (nunca crean su ruta en el disco local).
"""

from __future__ import annotations

import errno
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

import pandas as pd

from glioma.data.wsi_state import BatchRecord, SlideRecord, stage_index
from glioma.evaluation.wsi_reports import failed_frame, patch_counts_frame, plot_wsi_qc_summary, summarize_state
from glioma.feature_extraction.nas_transfer import (check_nas_ready, index_job_files, slide_transfer_pairs, sync_tables,
                                                    transfer_pairs)
from glioma.feature_extraction.trident_runner import expected_feature_path
from glioma.utils.atomic_io import write_csv_atomic, write_json_atomic

if TYPE_CHECKING:  # pragma: no cover
    from glioma.feature_extraction.wsi_pipeline import PipelineContext

logger = logging.getLogger(__name__)


def merge_csv(path: Path, rows: list[dict[str, Any]], key: str) -> None:
    """Añade ``rows`` a un CSV por lote reemplazando las filas con la misma ``key`` (escritura atómica)."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype=str)
        new = pd.concat([old[~old[key].isin(new[key].astype(str))], new.astype(str)])
    write_csv_atomic(new, path)


def slide_pairs(ctx: "PipelineContext", batch: BatchRecord, slide: SlideRecord, job_files: Sequence[Path]) -> list:
    """Pares (local, destino NAS) de la lámina; vacío si falta el ``.h5`` de embeddings local (artefacto obligatorio).

    Con el NAS desactivado los destinos no se usan: la lista solo certifica que los artefactos locales existen.
    """
    pairs = slide_transfer_pairs(ctx.nas, batch.name, ctx.job_dir(batch), job_files, slide.slide_id,
                                 ctx.paths["wsi_features_cache"])
    feature = expected_feature_path(ctx.trident, ctx.job_dir(batch), slide.slide_id)
    return pairs if any(src == feature for src, _ in pairs) else []


def write_reports(ctx: "PipelineContext") -> dict[str, Any]:
    """Escribe K_n, informe de fallos, resumen JSON y figura de QC a partir del estado; devuelve el resumen."""
    counts, failed = patch_counts_frame(ctx.state), failed_frame(ctx.state)
    summary = {**summarize_state(ctx.state), "nas_enabled": ctx.nas.enabled}
    write_csv_atomic(counts, ctx.paths["wsi_patch_counts"])
    write_csv_atomic(failed, ctx.paths["wsi_failed_report"])
    write_json_atomic(summary, ctx.paths["wsi_summary_metrics"], indent=1, ensure_ascii=False)
    tables = sorted(ctx.paths["wsi_qc_dir"].glob("wsi_qc_batch_*.csv"))
    if tables:
        plot = ctx.paths["wsi_qc_plot"]
        plot_wsi_qc_summary(pd.concat([pd.read_csv(t) for t in tables]), counts, plot.parent, plot.name)
    return summary


def publish_tables(ctx: "PipelineContext", batch: BatchRecord) -> None:
    """Copia al NAS el QC, la tabla de transferencia, K_n, el informe de fallos y el estado (tras guardarlo).

    Raises:
        NASUnavailableError: Si el NAS no está disponible.
    """
    check_nas_ready(ctx.nas.root)
    ctx.state.save()
    tables = [ctx.batch_file("wsi_qc_dir", batch, "wsi_qc_{name}.csv"),
              ctx.batch_file("wsi_transfer_dir", batch, "transfer_manifest_{name}.csv"), ctx.paths["wsi_patch_counts"],
              ctx.paths["wsi_failed_report"], ctx.state.path]
    logger.info("%s: %d tablas copiadas al NAS", batch.name, sync_tables(ctx.nas, tables))


def sync_existing_to_nas(ctx: "PipelineContext", batch_indices: Optional[Sequence[int]] = None) -> dict[str, int]:
    """Vuelca al NAS lo ya procesado (láminas en ``PROCESSED`` o posterior) sin cambiar el estado ni borrar nada.

    Pensado para activar el NAS DESPUÉS de haber ejecutado el pipeline sin él: los ``.h5`` de Trident y las tablas siguen en
    local, así que se copian con la misma verificación SHA-256 (idempotente: lo ya copiado se omite).

    Returns:
        ``{"slides", "files_copied", "files_skipped", "slides_missing"}`` (``slides_missing``: sin ``.h5`` local o con
        error de copia; se avisan en el log).

    Raises:
        NASUnavailableError: Si el NAS no existe o no admite escritura. ``OSError`` (ENOSPC): NAS lleno.
    """
    check_nas_ready(ctx.nas.root)
    write_reports(ctx)  # K_n e informe de fallos actualizados antes de copiarlos
    totals = {"slides": 0, "files_copied": 0, "files_skipped": 0, "slides_missing": 0}
    min_stage = stage_index("PROCESSED")
    for batch in sorted(ctx.state.batches.values(), key=lambda b: b.index):
        if batch_indices is not None and batch.index not in batch_indices:
            continue
        job_files = index_job_files(ctx.job_dir(batch)) if ctx.job_dir(batch).exists() else []
        rows: list[dict[str, Any]] = []
        for slide in (s for s in batch.slides.values() if stage_index(s.stage) >= min_stage):
            pairs = slide_pairs(ctx, batch, slide, job_files)
            try:
                copied = transfer_pairs(pairs, ctx.nas.chunk_size_bytes) if pairs else []
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    raise
                logger.warning("%s: copia al NAS fallida: %s", slide.slide_id, exc)
                copied = []
            if not copied:
                totals["slides_missing"] += 1
                logger.warning("%s: sin .h5 local o copia fallida; no se sincroniza", slide.slide_id)
                continue
            rows += [{"slide_id": slide.slide_id, **r} for r in copied]
            totals["slides"] += 1
            totals["files_copied"] += sum(r["action"] == "copied" for r in copied)
            totals["files_skipped"] += sum(r["action"] == "skipped" for r in copied)
        if rows:
            merge_csv(ctx.batch_file("wsi_transfer_dir", batch, "transfer_manifest_{name}.csv"), rows, "slide_id")
        publish_tables(ctx, batch)
    return totals
