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
T1_COL = "tau_matching_anat"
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


def t1_matching(tau: pd.DataFrame) -> dict[str, int]:
    """Among participants with repeat tau scans: one T1 for all scans, or a new T1 per scan?"""
    n_scans = tau.groupby(ID_COL).size()
    n_t1 = tau.groupby(ID_COL)[T1_COL].nunique()[n_scans > 1]
    n_scans = n_scans[n_scans > 1]
    return {
        "participants with >=2 scans": len(n_scans),
        "one T1 for all scans": int((n_t1 == 1).sum()),
        "one T1 per scan": int((n_t1 == n_scans).sum()),
        "in between": int(((n_t1 > 1) & (n_t1 < n_scans)).sum()),
    }


def dk_columns(table: pd.DataFrame) -> tuple[list[str], list[str]]:
    """The table's DK region columns that hold values, and its composite columns."""
    dk = [c for c in table.columns if c.startswith(DK_PREFIX)]
    composites = [c for c in dk if any(k in c for k in ("braak", "meta", "mean"))]
    regions = [c for c in dk if c not in composites and table[c].notna().any()]
    return regions, composites


def schaefer_global_column(table: pd.DataFrame) -> str:
    """The pipeline's global Schaefer tau SUVR (the lab's positivity measure, cut-off 1.3)."""
    matches = [c for c in table.columns if c.startswith("tau.SUVR.Schaefer") and "global" in c]
    if len(matches) != 1:
        raise KeyError(f"Expected one global Schaefer tau column, found {matches}")
    return matches[0]


def composite_definitions(tau: pd.DataFrame) -> dict[str, tuple[dict[str, float], float]]:
    """Recover each table composite as weights on the DK regions by least squares.
    Returns, per composite, the regions with non-zero weight and the largest absolute residual
    (about 0 for an exact linear formula such as an unweighted mean)."""
    regions, composites = dk_columns(tau)
    complete = tau.dropna(subset=regions + composites)
    X = complete[regions].to_numpy(float)
    definitions = {}
    for composite in composites:
        y = complete[composite].to_numpy(float)
        weights, *_ = np.linalg.lstsq(X, y, rcond=None)
        used = {r.removeprefix(DK_PREFIX): round(float(w), 3)
                for r, w in zip(regions, weights) if abs(w) > 0.01}
        definitions[composite.removeprefix(DK_PREFIX)] = (used, float(np.abs(y - X @ weights).max()))
    return definitions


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
