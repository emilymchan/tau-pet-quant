"""Tau positivity: thresholds and A4 tau groups.

One definition is used everywhere: meta-temporal SUVR > META_TEMPORAL_THRESHOLD. It was set in
notebook 06 as mean + 2 SD of amyloid-negative, cognitively normal ADNI participants (train and
validation only, first included scan) and is fixed here so it cannot drift. The lab's global
Schaefer > 1.3 is kept only for a supplementary comparison (see docs/findings.md, Decisions).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from sklearn.mixture import GaussianMixture

META_TEMPORAL_THRESHOLD = 1.316
GLOBAL_SCHAEFER_CUTOFF = 1.3  # lab definition, supplementary comparison only


def reference_threshold(values: pd.Series, n_sd: float = 2.0) -> float:
    """Mean + n_sd x SD of a reference group (amyloid-negative, cognitively normal)."""
    return float(values.mean() + n_sd * values.std())


def mixture_threshold(values: pd.Series, seed: int = 0) -> float:
    """Fit two Gaussians and return where their weighted densities cross, between the means."""
    x = values.to_numpy(float).reshape(-1, 1)
    model = GaussianMixture(n_components=2, random_state=seed).fit(x)
    means = model.means_.ravel()
    grid = np.linspace(means.min(), means.max(), 2000).reshape(-1, 1)
    low, high = np.argsort(means)
    density = model.predict_proba(grid)  # share of each component at each grid point
    return float(grid[np.argmax(density[:, high] > density[:, low]), 0])


def matched_threshold(values: pd.Series, positive: pd.Series) -> float:
    """The cut-off on ``values`` that best reproduces ``positive`` (maximum Youden's J)."""
    fpr, tpr, cutoffs = roc_curve(positive.astype(int), values)
    return float(cutoffs[np.argmax(tpr - fpr)])


def a4_groups(targets: pd.DataFrame, cutoff: float = META_TEMPORAL_THRESHOLD,
              measure: str = "temporal_meta") -> pd.Series:
    """Per participant: 'single scan', 'positive at baseline', 'converter' (negative at the
    first scan, positive at a later one) or 'stable negative'."""
    included = targets[targets["include"]].sort_values(["ID", "scan_date"])
    positive = included[measure] > cutoff
    first = positive.groupby(included["ID"]).first()
    ever = positive.groupby(included["ID"]).any()
    n_scans = included.groupby("ID").size()
    groups = pd.Series("stable negative", index=n_scans.index, name="tau_group")
    groups[ever & ~first] = "converter"
    groups[first] = "positive at baseline"
    groups[n_scans < 2] = "single scan"
    return groups
