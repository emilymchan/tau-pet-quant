"""Scan table: one row per tau PET session folder, built once and cached as parquet.

Walking ~2,400 session folders on lustre and reading ~2,500 NIfTI headers takes minutes, so
``load_scan_table`` builds the table on first use and later reads it from the derived folder.
Only file names and NIfTI headers are read; voxel data never is.

Folder layout: ``<root>/sub-<ID>/pet-AV1451/ses-<YYYY-MM-DD>/``. Each session holds the raw PET
(``sub-<ID>_ses-<date>_pet-AV1451.nii[.gz]``) plus pipeline outputs; the per-scan regional SUVRs
are CSVs in ``label_INFCER/``.
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import nibabel as nib
import pandas as pd

from taupet.config import COHORT_ROOTS, derived_dir

TRACER_DIR = "pet-AV1451"
N_THREADS = 16
_RAW = re.compile(r"^sub-[^_]+_ses-[^_]+_pet-AV1451\.nii(\.gz)?$", re.IGNORECASE)
_SUVR_NATIVE = re.compile(
    r"^sub-[^_]+_ses-[^_]+_pet-AV1451_flirtT1reg_INFCER_SUVR\.nii(\.gz)?$", re.IGNORECASE
)
_SUVR_MNI = re.compile(
    r"^wsub-[^_]+_ses-[^_]+_pet-AV1451_flirtT1reg_INFCER_SUVR\.nii(\.gz)?$", re.IGNORECASE
)
_SES_DATE = re.compile(r"^ses-(\d{4})-(\d{2})-(\d{2})$")
DK_CSV_GLOB = "label_INFCER/ROI_aparc_DK40_SUVR_*.csv"


def session_date(session_name: str) -> date | None:
    """Date encoded in a ``ses-YYYY-MM-DD`` folder name (nominal in A4)."""
    match = _SES_DATE.match(session_name)
    return date(*map(int, match.groups())) if match else None


def pick_raw(candidates: list[Path]) -> Path | None:
    """One raw PET per scan. ADNI sometimes stores the same image as .nii and .nii.gz;
    prefer .nii.gz so the choice is deterministic."""
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: (not p.name.lower().endswith(".gz"), p.name))[0]


def raw_geometry(path: Path, prefix: str = "") -> dict:
    """Grid of a NIfTI from its header only; ``prefix`` names the image (e.g. 't1_')."""
    image = nib.load(str(path))
    header = image.header
    shape = tuple(int(v) for v in header.get_data_shape())
    zooms = tuple(round(float(v), 4) for v in header.get_zooms()[:3])
    geometry = {
        "ndim": len(shape),
        "nx": shape[0], "ny": shape[1], "nz": shape[2],
        "dx": zooms[0], "dy": zooms[1], "dz": zooms[2],
        "orientation": "".join(nib.aff2axcodes(image.affine)),
        "dtype": str(header.get_data_dtype()),
        "axial_fov_mm": round(shape[2] * zooms[2], 2),
    }
    return {f"{prefix}{key}": value for key, value in geometry.items()}


def dk_csv_variant(path: Path) -> str:
    """Filename ending after 'flirtT1reg_': INFCER_SUVR (ADNI), or the truncated INFCE / IN (A4).
    Returns 'unknown' otherwise, so a full (ID-bearing) filename is never passed on."""
    match = re.search(r"flirtT1reg_([A-Za-z_]+)$", path.stem)
    return match.group(1) if match else "unknown"


def scan_record(scan: Path, cohort: str, read_header: bool = True) -> dict:
    """Everything the later notebooks need to know about one session folder."""
    names = [p.name for p in scan.iterdir()]
    raws = [scan / n for n in names if _RAW.match(n)]
    raw = pick_raw(raws)
    suvr_t1 = pick_raw([scan / n for n in names if _SUVR_NATIVE.match(n)])
    suvr_mni = pick_raw([scan / n for n in names if _SUVR_MNI.match(n)])
    dk = sorted(scan.glob(DK_CSV_GLOB))
    record = {
        "cohort": cohort,
        "subject": scan.parent.parent.name.removeprefix("sub-"),
        "session": scan.name,
        "session_date": session_date(scan.name),
        "scan_dir": str(scan),
        "raw_path": str(raw) if raw else None,
        "n_raw_files": len(raws),
        "has_suvr_native": suvr_t1 is not None,
        "has_suvr_mni": suvr_mni is not None,
        "dk_csv": str(dk[0]) if dk else None,
        "dk_csv_variant": dk_csv_variant(dk[0]) if dk else None,
        "has_gz_run": any(".gz_" in n for n in names),
    }
    record["usable"] = bool(raw and suvr_t1 and suvr_mni and dk)
    if read_header:
        # raw PET (model input), SUVR image in native T1 space, SUVR image in MNI space
        for prefix, path in (("", raw), ("t1_", suvr_t1), ("mni_", suvr_mni)):
            if path is None:
                continue
            try:
                record.update(raw_geometry(path, prefix))
            except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
                record[f"{prefix}header_error"] = type(error).__name__
    return record


def build_scan_table(cohort: str, root: Path | None = None, read_header: bool = True) -> pd.DataFrame:
    root = root or COHORT_ROOTS[cohort]
    scans = sorted(p for p in root.glob(f"sub-*/{TRACER_DIR}/ses-*") if p.is_dir())
    # Threads, because the time is spent waiting on lustre, not computing.
    with ThreadPoolExecutor(max_workers=N_THREADS) as pool:
        records = list(pool.map(lambda s: scan_record(s, cohort, read_header), scans))
    table = pd.DataFrame(records)
    table["session_date"] = pd.to_datetime(table["session_date"])
    return table


def scan_table_path(cohort: str) -> Path:
    return derived_dir() / f"scan_table_{cohort}.parquet"


def load_scan_table(cohort: str, rebuild: bool = False) -> pd.DataFrame:
    """Cached scan table; built (minutes) on first call or when ``rebuild=True``."""
    path = scan_table_path(cohort)
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    table = build_scan_table(cohort)
    table.to_parquet(path, index=False)
    return table


def build_file_table(scans: pd.DataFrame) -> pd.DataFrame:
    """One row per file below each session folder: scan_dir and path relative to it.
    os.walk takes file types from the directory listing, avoiding one stat call per file."""

    def list_files(scan_dir: str) -> list[dict]:
        return [
            {"scan_dir": scan_dir, "relative_path": os.path.relpath(os.path.join(folder, name), scan_dir)}
            for folder, _, names in os.walk(scan_dir)
            for name in names
        ]

    with ThreadPoolExecutor(max_workers=N_THREADS) as pool:
        per_scan = pool.map(list_files, scans["scan_dir"])
    return pd.DataFrame([row for rows in per_scan for row in rows])


def load_file_table(cohort: str, rebuild: bool = False) -> pd.DataFrame:
    """Cached file listing (a few minutes to build): lets notebooks count file kinds quickly."""
    path = derived_dir() / f"file_table_{cohort}.parquet"
    if path.exists() and not rebuild:
        return pd.read_parquet(path)
    table = build_file_table(load_scan_table(cohort))
    table.to_parquet(path, index=False)
    return table


def read_dk_csv(path: str | Path) -> dict[str, float]:
    """Regional SUVRs from one per-scan DK CSV (header row + one value row)."""
    frame = pd.read_csv(path)
    return frame.drop(columns="names").iloc[0].astype(float).to_dict()
