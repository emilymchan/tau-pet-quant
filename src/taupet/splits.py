"""Participant-level ADNI split into train / validation / test (A4 is external test only).

Participants are stratified by diagnosis at their first included scan, tertile of baseline
meta-temporal SUVR, and whether they have repeat scans, so every split spans the full range of
tau and diagnosis and the test set keeps its share of longitudinal participants. The split is
saved once to the derived folder (it holds participant IDs) and never rebuilt silently; the seed
makes it reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from taupet.config import cached_table
from taupet.targets import load_targets

FRACTIONS = {"train": 0.7, "validation": 0.1, "test": 0.2}
SEED = 20261202
N_FOLDS = 5  # cross-validation over train + validation, for comparing settings


def participant_strata(targets: pd.DataFrame) -> pd.Series:
    """Stratum label per participant (index: ID), from included scans only."""
    included = targets[targets["include"]].sort_values(["ID", "scan_date"])
    first = included.groupby("ID").first()
    tau = pd.qcut(first["temporal_meta"], 3, labels=["tau_low", "tau_mid", "tau_high"]).astype(str)
    repeat = np.where(included.groupby("ID").size() >= 2, "repeat", "single")
    return first["DX"].fillna("DX_unknown").astype(str) + "|" + tau + "|" + repeat


def assign_split(strata: pd.Series, fractions: dict[str, float] = FRACTIONS, seed: int = SEED) -> pd.Series:
    """Within each stratum, shuffle participants and cut by the cumulative fractions."""
    rng = np.random.default_rng(seed)
    split = {}
    for _, ids in sorted(strata.groupby(strata).groups.items()):
        ids = rng.permutation(sorted(ids))
        cuts = np.round(np.cumsum(list(fractions.values()))[:-1] * len(ids)).astype(int)
        for name, part in zip(fractions, np.split(ids, cuts)):
            split.update(dict.fromkeys(part, name))
    return pd.Series(split, name="split").rename_axis("ID")


def build_split() -> pd.DataFrame:
    strata = participant_strata(load_targets("ADNI"))
    return pd.concat([assign_split(strata), strata.rename("stratum")], axis=1).reset_index()


def load_split() -> pd.DataFrame:
    """ADNI participant split (ID, split, stratum); built once, then always read from disk."""
    return cached_table("split_ADNI.csv", build_split)


def assign_folds(strata: pd.Series, n_folds: int = N_FOLDS, seed: int = SEED) -> pd.Series:
    """Fold number per participant: within each stratum, shuffle and deal out like cards.

    Dealing continues where the previous stratum stopped, so fold sizes differ by at most one.
    """
    rng = np.random.default_rng(seed)
    folds, next_fold = {}, 0
    for _, ids in sorted(strata.groupby(strata).groups.items()):
        for participant in rng.permutation(sorted(ids)):
            folds[participant] = next_fold
            next_fold = (next_fold + 1) % n_folds
    return pd.Series(folds, name="fold").rename_axis("ID")


def build_folds() -> pd.DataFrame:
    split = load_split()
    pool = split[split["split"].isin(["train", "validation"])]
    return assign_folds(pool.set_index("ID")["stratum"]).reset_index()


def load_folds() -> pd.Series:
    """Cross-validation folds over ADNI train + validation (test stays out); index: ID.
    Built once from the saved split, then always read from disk (folds_ADNI.csv)."""
    return cached_table("folds_ADNI.csv", build_folds).set_index("ID")["fold"]
