"""Helpers for printing aggregate-only summaries without leaking participant IDs."""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable

# IDs appear as sub-X / sub_X and session dates as ses-YYYY-MM-DD / ses_YYYY_MM_DD.
_SUB = re.compile(r"sub[-_][A-Za-z0-9]+", re.IGNORECASE)
_SES = re.compile(r"ses[-_]\d{4}[-_]\d{2}[-_]\d{2}", re.IGNORECASE)
ID_LEAK_PATTERN = re.compile(
    r"sub[-_][a-z0-9]|ses[-_]\d|\d{4}[-_/]\d{2}[-_/]\d{2}", re.IGNORECASE
)


def mask_ids(text: str) -> str:
    """Replace subject IDs and session dates with ``{sub}`` and ``{ses}``."""
    return _SES.sub("{ses}", _SUB.sub("{sub}", str(text)))


def norm(name: str) -> str:
    """Lower-case letters and digits only, so 'n.tau.visits' equals 'n_tau_visits'."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def quantiles(values: Iterable[float], digits: int = 2) -> str:
    """min / 5% / 25% / median / 75% / 95% / max as one line, never single rows."""
    values = [float(v) for v in values]
    if len(values) < 2:
        return f"n={len(values)}"
    qs = statistics.quantiles(values, n=20, method="inclusive")
    picks = [min(values), qs[0], qs[4], qs[9], qs[14], qs[18], max(values)]
    return f"n={len(values)}  min/5/25/50/75/95/max = " + " / ".join(
        f"{v:.{digits}f}" for v in picks
    )
