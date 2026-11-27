"""The A4 participant table and its link to the scan folders.

The table (one row per participant visit) holds tau SUVRs for more A4/LEARN participants than
the local scan folders. Dates in both are nominal: baseline is set to 1 January and later visits
fall on protocol weeks, so intervals between scans are schedule values, not real time.
"""

from __future__ import annotations

import pandas as pd

from taupet.config import A4_TABLE
from taupet.reporting import norm

ID_COL = "ID"
TAU_DATE = "EXAMDATE_tau"
TAU_FUP = "tau_fup_yrs"
TAU_SES = "ses_tau"
DK_PREFIX = "tau.SUVR.DK."
WEEKS_PER_YEAR = 365.25 / 7


def load_a4_table() -> pd.DataFrame:
    return pd.read_csv(A4_TABLE, low_memory=False)


def tau_scans(table: pd.DataFrame) -> pd.DataFrame:
    """One row per participant and tau session (the table repeats them on visit rows)."""
    tau = table[table[TAU_FUP].notna()].drop_duplicates([ID_COL, TAU_SES]).copy()
    tau[TAU_DATE] = pd.to_datetime(tau[TAU_DATE], errors="coerce")
    return tau.sort_values([ID_COL, TAU_FUP])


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
    lookup = {
        (row.subject, row.session_date): row.scan_dir
        for row in scans.itertuples()
    }
    linked = tau.copy()
    linked["subject"] = linked[ID_COL].map(id_map)
    linked["scan_dir"] = [
        lookup.get((s, d)) for s, d in zip(linked["subject"], linked[TAU_DATE])
    ]
    linked["link_method"] = "exact date"
    linked.loc[linked["subject"].isna(), "link_method"] = "no scan folder"
    linked.loc[linked["subject"].notna() & linked["scan_dir"].isna(), "link_method"] = "date not found"
    return linked
