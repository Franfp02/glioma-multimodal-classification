"""Conector de metadatos TCGA-LGG / TCGA-GBM: GDC (``/cases``, ``/files``) + suplemento molecular.

Fuentes de cada variable (ver ``configs/config_global.yaml``):
    * Identificadores, demografía, supervivencia y recuentos de archivos proceden de la API de GDC.
    * ``idh_status``, ``codeletion_1p19q`` y demás marcadores moleculares, histología y grado
      originales proceden de la tabla suplementaria (GDC no los expone; véase ``molecular_supplement.py``).

Unidades: ``age_at_diagnosis`` en AÑOS (GDC lo da en días; se divide por 365.25);
``days_to_*`` en días.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from glioma.data.gdc_client import GDCClient, f_and, f_eq, f_in
from glioma.data.molecular_supplement import load_molecular_supplement, normalize_codel, normalize_idh
from glioma.utils.config import load_config, resolve_path

logger = logging.getLogger(__name__)

TARGET_COLUMN: str = "Clase_Molecular"
DAYS_PER_YEAR: float = 365.25
ALIQUOT_BARCODE_LENGTH: int = 28  # p. ej. 'TCGA-02-0003-01A-01R-1849-01' (alícuota de RNA)
_UNKNOWN_TOKENS: frozenset[str] = frozenset({"none", "nan", "unknown", "not reported", "unspecified", "not allowed to collect"})
_CASE_FIELDS: list[str] = [
    "submitter_id", "project.project_id", "demographic.gender", "demographic.sex_at_birth",
    "demographic.vital_status",
    "demographic.days_to_death", "diagnoses.age_at_diagnosis", "diagnoses.days_to_last_follow_up",
    "diagnoses.diagnosis_is_primary_disease", "diagnoses.classification_of_tumor",
    "follow_ups.days_to_follow_up",
]
_FILE_FIELDS: list[str] = [
    "file_id", "file_name", "md5sum", "file_size", "state", "cases.submitter_id",
    "cases.samples.submitter_id", "cases.samples.sample_type",
    "cases.samples.portions.analytes.aliquots.submitter_id",  # barcode completo de la alícuota (centro y placa)
]


def extract_aliquot_barcode(sample: dict[str, Any], file_id: str) -> str:
    """Barcode de la alícuota asociada al archivo (``''`` si GDC no la devuelve, p. ej. imágenes de láminas).

    Raises:
        RuntimeError: Si el archivo se asocia a varias alícuotas o la alícuota no pertenece a su muestra
            (no se adivina: sería un error silencioso de trazabilidad).
    """
    aliquots = {a["submitter_id"] for portion in sample.get("portions") or []
                for analyte in portion.get("analytes") or [] for a in analyte.get("aliquots") or []}
    if len(aliquots) > 1:
        raise RuntimeError(f"Archivo {file_id} asociado a varias alícuotas: {sorted(aliquots)}")
    barcode = next(iter(aliquots), "")
    if barcode and not barcode.startswith(sample["submitter_id"]):
        raise RuntimeError(f"Alícuota {barcode} no pertenece a la muestra {sample['submitter_id']} (archivo {file_id})")
    return barcode


class TCGAParser:
    """Construye la tabla de metadatos TCGA, la variable objetivo y los manifiestos GDC.

    Args:
        client: Cliente GDC (por defecto se crea uno con la config global).
        supplement_path: Tabla suplementaria molecular (por defecto ``molecular_supplement.path``).
    """

    def __init__(self, client: Optional[GDCClient] = None, supplement_path: Optional[Path] = None) -> None:
        cfg = load_config("global")
        self._dl: dict[str, Any] = cfg["tcga_download"]
        self.client = client or GDCClient()
        self.projects: list[str] = self._dl["projects"]
        self.classes: list[str] = cfg["project"]["classes"]
        self.manifest_columns: list[str] = self._dl["manifest_columns"]
        self.supplement_path = Path(supplement_path) if supplement_path else resolve_path(
            self._dl["molecular_supplement"]["path"])
        self._files_cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ target
    @staticmethod
    def assign_target_class(idh_status: Any, codeletion_1p19q: Any) -> Optional[str]:
        """Asigna ``Clase_Molecular`` a partir de IDH y 1p/19q.

        Reglas: ``Wildtype`` da ``IDH_WT`` (independiente de 1p/19q); ``Mutant`` con ``codel`` da
        ``IDH_Mut_Codel``; ``Mutant`` con ``non-codel`` da ``IDH_Mut_Noncodel``. Un IDH nulo o desconocido,
        o ``Mutant`` con 1p/19q nulo o desconocido, devuelve ``None`` (descarte por falta de información).
        """
        idh, codel = normalize_idh(idh_status), normalize_codel(codeletion_1p19q)
        if idh == "Wildtype":
            return "IDH_WT"
        if idh == "Mutant" and codel == "codel":
            return "IDH_Mut_Codel"
        if idh == "Mutant" and codel == "non-codel":
            return "IDH_Mut_Noncodel"
        return None

    # ------------------------------------------------------------------ /cases
    @staticmethod
    def _parse_case(hit: dict[str, Any]) -> dict[str, Any]:
        """Aplana un caso de GDC eligiendo el diagnóstico PRIMARIO (no progresiones/recurrencias)."""
        diagnoses = hit.get("diagnoses") or []
        primary = [d for d in diagnoses if d.get("diagnosis_is_primary_disease") is True]
        primary = primary or [d for d in diagnoses if str(d.get("classification_of_tumor")).lower() == "primary"]
        age_days = next((d["age_at_diagnosis"] for d in primary + diagnoses
                         if d.get("age_at_diagnosis") is not None), None)
        follow = [d.get("days_to_last_follow_up") for d in diagnoses] + [
            f.get("days_to_follow_up") for f in hit.get("follow_ups") or []]
        follow = [v for v in follow if v is not None]
        demographic = hit.get("demographic") or {}
        # GDC >= release 4x rellena `sex_at_birth` y deja `gender` vacío; se acepta cualquiera de los dos.
        gender = demographic.get("gender") or demographic.get("sex_at_birth")
        gender = None if str(gender).lower() in _UNKNOWN_TOKENS else gender
        vital = demographic.get("vital_status")
        vital = None if str(vital).lower() in _UNKNOWN_TOKENS else vital
        patient_id = hit["submitter_id"]
        return {
            "patient_id": patient_id,
            "tss_code": patient_id[5:7],  # posiciones 6-7 (1-indexadas) de 'TCGA-06-0125'
            "cohort_project": hit["project"]["project_id"],
            "age_at_diagnosis": round(age_days / DAYS_PER_YEAR, 2) if age_days is not None else np.nan,
            "gender": gender,
            "vital_status": vital,
            "days_to_last_follow_up": max(follow) if follow else np.nan,  # máximo entre diagnósticos y follow-ups
            "days_to_death": demographic.get("days_to_death", np.nan),
        }

    def get_clinical_cases(self) -> pd.DataFrame:
        """Casos de TCGA-LGG y TCGA-GBM con identificadores, demografía y supervivencia (``/cases``)."""
        hits = self.client.query("cases", f_in("project.project_id", self.projects), _CASE_FIELDS, "submitter_id")
        frame = pd.DataFrame([self._parse_case(h) for h in hits]).sort_values("patient_id")
        if frame["patient_id"].duplicated().any() or not frame["patient_id"].str.len().eq(12).all():
            raise RuntimeError("patient_id duplicado o con longitud != 12 en /cases")
        return frame.reset_index(drop=True)

    # ------------------------------------------------------------------ /files
    def _primary_files(self, kind: str) -> pd.DataFrame:
        """Archivos primarios (``sample_type_code == '01'``) de RNA-Seq o WSI; una sola consulta por tipo."""
        if kind in self._files_cache:
            return self._files_cache[kind]
        spec = self._dl[kind]
        conditions = [f_in("cases.project.project_id", self.projects),
                      f_eq("data_category", spec["data_category"]), f_eq("data_type", spec["data_type"])]
        if kind == "rnaseq":
            conditions.append(f_eq("analysis.workflow_type", spec["workflow_type"]))
        else:
            conditions.append(f_eq("experimental_strategy", spec["experimental_strategy"]))
        hits = self.client.query("files", f_and(*conditions), _FILE_FIELDS, "file_id")

        rows = []
        for hit in hits:
            case, = hit["cases"]  # cada archivo de estos tipos pertenece a un único caso
            sample, = case["samples"]
            barcode = sample["submitter_id"]
            code = barcode[13:15]  # posiciones 14-15 del barcode TCGA: tipo de muestra
            if (code == spec["sample_type_code"]) != (sample["sample_type"] == "Primary Tumor"):
                raise RuntimeError(f"Inconsistencia tipo de muestra en {barcode}: {sample['sample_type']}")
            aliquot = extract_aliquot_barcode(sample, hit["file_id"])
            if kind == "rnaseq" and code == spec["sample_type_code"] and len(aliquot) != ALIQUOT_BARCODE_LENGTH:
                raise RuntimeError(f"Archivo RNA-Seq {hit['file_id']}: alícuota {aliquot!r} no tiene "
                                   f"{ALIQUOT_BARCODE_LENGTH} caracteres")
            rows.append({"id": hit["file_id"], "filename": hit["file_name"], "md5": hit["md5sum"],
                         "size": hit["file_size"], "state": hit["state"], "patient_id": case["submitter_id"],
                         "sample_barcode": barcode, "sample_type_code": code, "aliquot_barcode": aliquot})
        frame = pd.DataFrame(rows, columns=[*self.manifest_columns, "patient_id", "sample_barcode", "sample_type_code",
                                            "aliquot_barcode"])
        frame = frame[frame["sample_type_code"] == spec["sample_type_code"]].sort_values("id").reset_index(drop=True)
        self._files_cache[kind] = frame
        return frame

    def count_primary_files(self) -> pd.DataFrame:
        """Recuentos por paciente de material primario (código de muestra ``01``).

        * ``recuento_muestras_rna_primarias``: MUESTRAS distintas con RNA-Seq (no archivos: en GDC 86
          pacientes tienen >1 archivo STAR-Counts de la misma muestra, p. ej. varias alícuotas).
        * ``recuento_imagenes_wsi``: IMÁGENES (láminas DX1, DX2...; un paciente puede tener hasta 17).
        """
        rna, wsi = self._primary_files("rnaseq"), self._primary_files("wsi")
        series = {"recuento_muestras_rna_primarias":
                  rna.groupby("patient_id")["sample_barcode"].nunique().rename("recuento_muestras_rna_primarias"),
                  "recuento_imagenes_wsi": wsi.groupby("patient_id").size().rename("recuento_imagenes_wsi")}
        return pd.concat(series.values(), axis=1).fillna(0).astype(int).rename_axis("patient_id").reset_index()

    def _manifest(self, kind: str, patient_ids: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        files = self._primary_files(kind)
        files = files[files["patient_id"].isin(set(patient_ids))].sort_values(["patient_id", "id"])
        manifest = files[self.manifest_columns].reset_index(drop=True)
        # `sample_barcode` y, en RNA-Seq, `aliquot_barcode` (28 car.) son trazabilidad extra: permiten elegir
        # 1 archivo por muestra y conocer centro/placa de secuenciación sin consultas adicionales.
        map_columns = ["id", "patient_id", "sample_barcode"] + (["aliquot_barcode"] if kind == "rnaseq" else [])
        file_map = files[map_columns].rename(columns={"id": "file_id"}).reset_index(drop=True)
        return manifest, file_map

    def get_rnaseq_manifest(self, patient_ids: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Manifiesto GDC (5 columnas) y mapeo (file_id, patient_id, sample_barcode, aliquot_barcode) de RNA-Seq."""
        return self._manifest("rnaseq", patient_ids)

    def get_wsi_candidate_manifest(self, patient_ids: Iterable[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Manifiesto GDC (5 columnas) y mapeo (file_id, patient_id) de WSIs diagnósticas primarias."""
        return self._manifest("wsi", patient_ids)

    # ------------------------------------------------------------------ tabla maestra
    def build_metadata_table(self) -> pd.DataFrame:
        """Tabla completa sin filtrar: GDC + suplemento molecular + ``Clase_Molecular`` + recuentos."""
        supplement = load_molecular_supplement(self.supplement_path, self._dl["molecular_supplement"])
        table = (self.get_clinical_cases()
                 .merge(supplement, on="patient_id", how="left")
                 .merge(self.count_primary_files(), on="patient_id", how="left"))
        for col in ("recuento_muestras_rna_primarias", "recuento_imagenes_wsi"):
            table[col] = table[col].fillna(0).astype(int)
        table[TARGET_COLUMN] = [self.assign_target_class(i, c)
                                for i, c in zip(table["idh_status"], table["codeletion_1p19q"])]
        logger.info("Pacientes GDC sin fila en el suplemento molecular (quedan sin target): %d",
                    int((~table["patient_id"].isin(supplement["patient_id"])).sum()))
        logger.info("Pacientes del suplemento ausentes en GDC (ignorados): %d",
                    int((~supplement["patient_id"].isin(table["patient_id"])).sum()))
        return table
