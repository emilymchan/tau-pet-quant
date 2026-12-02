"""Paths to the source data and to the derived-data folder.

The repository holds code only. Anything derived from participant data (caches, splits,
per-scan tables) goes to the derived folder, which lives outside the repository because
those files contain participant IDs and paths that reveal them.

Override the derived folder with the environment variable ``TAUPET_DERIVED_DIR``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

COHORT_ROOTS: dict[str, Path] = {
    "ADNI": Path("/lustre/groups/iml/data/brain/ADNI/dataset"),
    "A4": Path("/lustre/groups/iml/data/brain/A4"),
}
A4_TABLE = COHORT_ROOTS["A4"] / "A4_DF_22_11_2024.csv"
ADNI_METADATA = Path("/lustre/groups/iml/data/brain/ADNI/metadata")
ADNI_TABLE = ADNI_METADATA / "ADNI_DF_11_2022_09_02_2024_interim.xlsx"
ADNI_MOCA = ADNI_METADATA / "MOCA_17Mar2025.csv"  # not in ADNI_TABLE

DEFAULT_DERIVED_DIR = Path("/lustre/groups/iml/projects/emily/tau-pet-quant/derived")


def cached_table(filename: str, build: Callable[[], pd.DataFrame], rebuild: bool = False) -> pd.DataFrame:
    """Load a table from the derived folder. If it doesn't exist yet (or rebuild=True),
    make it with build() and save it first.

    The file extension picks the format: .parquet for large internal caches, .csv for tables
    people may want to open themselves (targets, split).
    """
    path = derived_dir() / filename
    if rebuild or not path.exists():
        table = build()
        if path.suffix == ".csv":
            table.to_csv(path, index=False)
        else:
            table.to_parquet(path, index=False)
    return read_table(path)


def read_table(path: Path) -> pd.DataFrame:
    """Read a saved table. For CSV, keep IDs as text (so '0021' stays '0021') and turn
    columns named '*_date' back into dates."""
    if path.suffix != ".csv":
        return pd.read_parquet(path)
    table = pd.read_csv(path, dtype={"ID": str})
    for column in [c for c in table.columns if c.endswith("_date")]:
        table[column] = pd.to_datetime(table[column])
    return table


def derived_dir() -> Path:
    """Folder for cached, participant-level outputs. Fails clearly if it is missing."""
    path = Path(os.environ.get("TAUPET_DERIVED_DIR", DEFAULT_DERIVED_DIR))
    if not path.is_dir():
        raise FileNotFoundError(
            f"Derived-data folder not found: {path}. Create it or set TAUPET_DERIVED_DIR."
        )
    return path
