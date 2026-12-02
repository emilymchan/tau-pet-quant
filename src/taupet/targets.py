"""Target tables: one row per tau scan linked to its images, with the DK regional SUVRs from the
cohort table, our composites, and exclusion flags (see docs/findings.md, Decisions).

Excluded scans are flagged rather than dropped, so sensitivity analyses can add them back.
"""

from __future__ import annotations

import pandas as pd

from taupet import tables
from taupet.config import cached_table
from taupet.inventory import load_scan_table

T1_GAP = "time.betw.tau.vs.anat.in.yrs"
MAX_T1_GAP_YEARS = 1.0
CSV_TOLERANCE = 1e-3


def _both(*names: str) -> list[str]:
    return [f"{side}{name}" for name in names for side in "lr"]


BRAAK3 = _both("fusiform", "lingual", "parahippocampal")  # the pipeline used rfusiform twice
BRAAK4 = _both("caudalanteriorcingulate", "rostralanteriorcingulate", "posteriorcingulate",
               "isthmuscingulate", "inferiortemporal", "middletemporal", "temporalpole", "insula")
BRAAK5 = _both("bankssts", "caudalmiddlefrontal", "inferiorparietal", "lateraloccipital",
               "lateralorbitofrontal", "medialorbitofrontal", "parsopercularis", "parsorbitalis",
               "parstriangularis", "precuneus", "rostralmiddlefrontal", "superiorfrontal",
               "superiorparietal", "superiortemporal", "supramarginal", "frontalpole",
               "transversetemporal")
BRAAK6 = _both("cuneus", "paracentral", "pericalcarine", "postcentral", "precentral")

# Unweighted means over DK regions; same definitions as the cohort tables except braak3/braak34.
COMPOSITES = {
    "braak1": _both("entorhinal"),
    "braak3": BRAAK3,
    "braak4": BRAAK4,
    "braak5": BRAAK5,
    "braak6": BRAAK6,
    "braak34": BRAAK3 + BRAAK4,
    "braak56": BRAAK5 + BRAAK6,
    "temporal_meta": _both("entorhinal", "fusiform", "inferiortemporal", "middletemporal"),
}


def add_composites(frame: pd.DataFrame) -> pd.DataFrame:
    """Add each composite as the unweighted mean of its DK region columns."""
    return frame.assign(**{name: frame[regions].mean(axis=1, skipna=False)
                           for name, regions in COMPOSITES.items()})


def build_targets(cohort: str) -> pd.DataFrame:
    scans = load_scan_table(cohort).query("usable")
    tau = tables.tau_scans(tables.load_table(cohort))
    linked = tables.link_to_scans(tau, scans).dropna(subset=["scan_dir"])
    linked = (linked.merge(tables.compare_with_csvs(linked, scans)[["scan_dir", "max_diff"]], on="scan_dir")
                    .merge(scans[["scan_dir", "raw_path"]], on="scan_dir"))

    regions, pipeline_composites = tables.dk_columns(tau)
    # RID and DX exist in ADNI only (RID links MoCA; DX is the diagnosis at the scan)
    optional = [c for c in ("RID", "DX", "amyloid_status") if c in linked]
    keys = [tables.ID_COL, *optional, "subject", "scan_dir", "raw_path"]
    targets = pd.concat([
        linked[keys],
        linked[tables.TAU_DATE].rename("scan_date"),
        linked[T1_GAP].astype(float).rename("t1_gap_years"),
        linked[tables.schaefer_global_column(tau)].astype(float).rename("schaefer_global"),
        linked[regions].astype(float).rename(columns=lambda c: c.removeprefix(tables.DK_PREFIX)),
    ], axis=1)
    targets = add_composites(targets)
    pipeline = linked[pipeline_composites].astype(float)
    targets[[f"pipeline_{c.removeprefix(tables.DK_PREFIX)}" for c in pipeline_composites]] = pipeline.to_numpy()

    targets["csv_mismatch"] = ~(linked["max_diff"] < CSV_TOLERANCE)  # no comparable regions counts as mismatch
    targets["t1_gap_over_1y"] = ~(targets["t1_gap_years"].abs() <= MAX_T1_GAP_YEARS)  # unknown gap counts too
    targets["include"] = ~(targets["csv_mismatch"] | targets["t1_gap_over_1y"])
    targets.insert(0, "cohort", cohort)
    return targets


def load_targets(cohort: str, rebuild: bool = False) -> pd.DataFrame:
    """Cached target table; building reads the cohort table and every linked DK CSV (minutes)."""
    return cached_table(f"targets_{cohort}.csv", lambda: build_targets(cohort), rebuild)
