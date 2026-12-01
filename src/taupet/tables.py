"""The ADNI and A4 participant tables, their link to the scan folders, and the check that their
regional SUVRs equal the per-scan CSVs.

Both tables have one row per participant visit, with tau scans in `EXAMDATE_tau` and
`tau.SUVR.DK.<region>` columns (plus composites such as braak1 and temporal_meta). A4 dates are
nominal: baseline is set to 1 January and later visits fall on protocol weeks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from taupet.config import A4_TABLE, ADNI_TABLE
from taupet.inventory import read_dk_csv
from taupet.reporting import norm

ID_COL = "ID"
TAU_DATE = "EXAMDATE_tau"
TAU_FUP = "tau_fup_yrs"  # A4 only
DK_PREFIX = "tau.SUVR.DK."
WEEKS_PER_YEAR = 365.25 / 7


def load_table(cohort: str) -> pd.DataFrame:
    if cohort == "A4":
        return pd.read_csv(A4_TABLE, low_memory=False)
    return pd.read_excel(ADNI_TABLE)


def tau_scans(table: pd.DataFrame) -> pd.DataFrame:
    """One row per participant and tau scan (the tables repeat them on visit rows)."""
    dk = [c for c in table.columns if c.startswith(DK_PREFIX)]
    tau = table[table[dk].notna().any(axis=1)].drop_duplicates([ID_COL, TAU_DATE]).copy()
    tau[TAU_DATE] = pd.to_datetime(tau[TAU_DATE], errors="coerce")
    return tau.sort_values([ID_COL, TAU_DATE])


def match_ids(table_ids: list[str], folder_labels: list[str]) -> dict[str, str]:
    """Table ID -> folder label: exact match, else the one label that ends with the ID
    (folder labels may carry a study prefix). Ambiguous or missing IDs are left out."""
    by_norm = {norm(label): label for label in folder_labels}
    mapping = {}
    for raw_id in table_ids:
        key = norm(raw_id)
        if key in by_norm:
            mapping[raw_id] = by_norm[key]
            continue
        hits = [label for n, label in by_norm.items() if n.endswith(key) or key.endswith(n)]
        if len(hits) == 1:
            mapping[raw_id] = hits[0]
    return mapping


def link_to_scans(tau: pd.DataFrame, scans: pd.DataFrame) -> pd.DataFrame:
    """Add ``scan_dir`` and ``link_method`` to tau rows, matching on (ID, exact date)."""
    id_map = match_ids(list(tau[ID_COL].dropna().unique()), list(scans["subject"].unique()))
    lookup = {(row.subject, row.session_date): row.scan_dir for row in scans.itertuples()}
    linked = tau.copy()
    linked["subject"] = linked[ID_COL].map(id_map)
    linked["scan_dir"] = [lookup.get((s, d)) for s, d in zip(linked["subject"], linked[TAU_DATE])]
    linked["link_method"] = "exact date"
    linked.loc[linked["subject"].isna(), "link_method"] = "no scan folder"
    linked.loc[linked["subject"].notna() & linked["scan_dir"].isna(), "link_method"] = "date not found"
    return linked


def compare_with_csvs(linked: pd.DataFrame, scans: pd.DataFrame) -> pd.DataFrame:
    """Per linked scan: regions compared and largest |table - CSV| SUVR difference.
    Regions empty in either source are skipped."""
    rows = linked.dropna(subset=["scan_dir"]).merge(scans[["scan_dir", "dk_csv"]], on="scan_dir")
    results = []
    for _, row in rows.iterrows():  # iterrows keeps the dotted column names usable
        csv_values = pd.Series(read_dk_csv(row["dk_csv"]))
        regions = [r for r in csv_values.index if DK_PREFIX + r in row.index]
        table_values = pd.to_numeric(row[[DK_PREFIX + r for r in regions]], errors="coerce")
        diff = np.abs(table_values.to_numpy(dtype=float) - csv_values[regions].to_numpy())
        finite = np.isfinite(diff)
        results.append({
            "scan_dir": row["scan_dir"],
            "n_regions": int(finite.sum()),
            "max_diff": diff[finite].max() if finite.any() else np.nan,
        })
    return pd.DataFrame(results)
