"""Agreement between model predictions and pipeline targets, as planned in the proposal.

For each region and composite: MAE, bias, Bland-Altman limits of agreement, ICC(A,1) and Pearson
r. Positivity agreement at the meta-temporal threshold. Agreement in annualised change for
participants with two or more scans.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import torch

from taupet.data import REGIONS, ScanDataset, augment
from taupet.models import ResNet18Regressor, ViTRegressor
from taupet.positivity import META_TEMPORAL_THRESHOLD
from taupet.targets import COMPOSITES, add_composites


def icc_a1(predicted: np.ndarray, true: np.ndarray) -> float:
    """ICC(A,1): two-way, absolute agreement, single measurement (McGraw & Wong 1996)."""
    y = np.column_stack([predicted, true])
    n, k = y.shape
    grand = y.mean()
    ss_rows = k * ((y.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((y.mean(axis=0) - grand) ** 2).sum()
    ss_error = ((y - grand) ** 2).sum() - ss_rows - ss_cols
    ms_rows, ms_cols = ss_rows / (n - 1), ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    return float((ms_rows - ms_error) / (ms_rows + (k - 1) * ms_error + k / n * (ms_cols - ms_error)))


def agreement(predicted: pd.Series, true: pd.Series) -> dict[str, float]:
    difference = predicted - true
    return {
        "mae": float(difference.abs().mean()),
        "bias": float(difference.mean()),
        "loa": float(1.96 * difference.std()),  # Bland-Altman: bias ± loa
        "icc": icc_a1(predicted.to_numpy(), true.to_numpy()),
        "r": float(np.corrcoef(predicted, true)[0, 1]),
    }


def agreement_table(predicted: pd.DataFrame, true: pd.DataFrame) -> pd.DataFrame:
    """One row per region and composite; both frames hold the 68 regions, one row per scan."""
    predicted, true = add_composites(predicted[REGIONS]), add_composites(true[REGIONS])
    return pd.DataFrame({column: agreement(predicted[column], true[column])
                         for column in [*REGIONS, *COMPOSITES]}).T


def positivity_agreement(predicted: pd.Series, true: pd.Series,
                         threshold: float = META_TEMPORAL_THRESHOLD) -> dict[str, float]:
    """Agreement on 'meta-temporal above threshold', with Cohen's kappa."""
    a, b = predicted > threshold, true > threshold
    observed = float((a == b).mean())
    chance = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return {"agreement": observed, "kappa": (observed - chance) / (1 - chance) if chance < 1 else np.nan,
            "positive_pipeline": int(b.sum()), "positive_model": int(a.sum()), "n": len(a)}


def annualised_change(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per participant with two or more scans: (last - first) / years between them; index = ID."""
    rows, ids = [], []
    for participant, scans in table.sort_values("scan_date").groupby("ID"):
        if len(scans) < 2:
            continue
        years = (scans["scan_date"].iloc[-1] - scans["scan_date"].iloc[0]).days / 365.25
        rows.append((scans[columns].iloc[-1] - scans[columns].iloc[0]) / years)
        ids.append(participant)
    return pd.DataFrame(rows, columns=columns, index=pd.Index(ids, name="ID"))


def bootstrap(ids: pd.Series, statistic: Callable[[np.ndarray], dict[str, float]],
              n_draws: int = 2000, seed: int = 0) -> pd.DataFrame:
    """``statistic`` recomputed on participants drawn with replacement; one row per draw.

    Participants, not scans, are resampled, because scans of one person are not independent.
    ``statistic`` receives the drawn participant IDs (with repeats).
    """
    rng = np.random.default_rng(seed)
    unique = ids.unique()
    return pd.DataFrame([statistic(rng.choice(unique, len(unique))) for _ in range(n_draws)])


def load_model(checkpoint_path: str, device: str) -> tuple[torch.nn.Module, np.ndarray, np.ndarray]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)  # our own file
    arch = checkpoint["config"].get("arch", "resnet18")  # runs before the ViT option were ResNets
    descriptions = checkpoint["model"].get("descriptions")  # template readout (taupet.atlas)
    model = (ViTRegressor(len(REGIONS), descriptions) if descriptions is not None else
             {"resnet18": ResNet18Regressor, "vit3dino": ViTRegressor}[arch](len(REGIONS))).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["mean"], checkpoint["sd"]


def predict(model: torch.nn.Module, mean: np.ndarray, sd: np.ndarray, volumes: np.ndarray,
            device: str, batch_size: int = 8, copies: int = 0, seed: int = 0) -> pd.DataFrame:
    """Predicted regional SUVRs, one row per scan, in the order of ``volumes``.

    With copies > 0, each scan's prediction is the average over the scan itself and that many
    randomly augmented copies (the training augmentation: small rotations and shifts, smoothing,
    intensity scaling, noise), so errors that depend on these details partly average out. Then
    ``sd_<name>`` columns also hold the SD over the copies (scan included) for each region and
    composite: the uncertainty score of protocol 6.6.
    """
    loader = torch.utils.data.DataLoader(ScanDataset(volumes, np.zeros((len(volumes), len(REGIONS)))),
                                         batch_size=batch_size, num_workers=2)
    generator = torch.Generator(device=device).manual_seed(seed)
    outputs = []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for scans, _ in loader:
            scans = scans.to(device)
            batch = [model(scans).float()] + [model(augment(scans, generator)).float() for _ in range(copies)]
            outputs.append(torch.stack(batch).cpu().numpy())
    every = np.concatenate(outputs, axis=1) * sd + mean  # copies (scan first) x scans x regions
    predicted = pd.DataFrame(every.mean(axis=0), columns=REGIONS)
    if copies == 0:
        return predicted
    each = np.stack([add_composites(pd.DataFrame(copy, columns=REGIONS)).to_numpy() for copy in every])
    spread = pd.DataFrame(each.std(axis=0, ddof=1), columns=[f"sd_{c}" for c in [*REGIONS, *COMPOSITES]])
    return pd.concat([predicted, spread], axis=1)
