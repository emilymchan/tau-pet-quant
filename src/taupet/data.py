"""Training data: harmonised scans held in memory, their regional targets, and augmentation.

At the start of a training job, `load_volumes` harmonises each scan once and keeps it in RAM as
float16 (about 6.6 MB per scan). Nothing is written to disk, and each raw file is read from
lustre once per job. `augment` runs on a whole batch, on the GPU.

The model predicts the 68 DK regions (REGIONS); composites are computed from the predictions
with the same formulas as the targets (`taupet.targets.add_composites`).
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from taupet.harmonise import BOX_SHAPE, VOXEL_MM, harmonise
from taupet.splits import load_split
from taupet.targets import COMPOSITES, load_targets

REGIONS = sorted(set().union(*COMPOSITES.values()))  # all 68 DK cortical regions

# Augmentation ranges (see docs/findings.md): small rotations, shifts (smaller vertically,
# because the box is anchored on the top of the head), smoothing to mimic lower-resolution
# scanners, global intensity scaling and noise.
MAX_ROTATION_DEG = 10.0
MAX_SHIFT_MM = (20.0, 20.0, 10.0)  # left-right, front-back, top-bottom
MAX_SMOOTHING_SIGMA_MM = 2.5
INTENSITY_SCALE = (0.9, 1.1)
MAX_NOISE_SD = 0.05


def scan_table(cohort: str, splits: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Included scans with raw path and regional targets; for ADNI, only the given splits."""
    targets = load_targets(cohort)
    targets = targets[targets["include"]]
    if splits is not None:
        targets = targets.merge(load_split()[["ID", "split"]], on="ID")
        targets = targets[targets["split"].isin(splits)]
    return targets.reset_index(drop=True)


def load_volumes(paths: list[str], workers: int = 1) -> np.ndarray:
    """Harmonise every scan once, in parallel; returns float16 array (n, *BOX_SHAPE)."""
    volumes = np.empty((len(paths), *BOX_SHAPE), dtype=np.float16)
    with ProcessPoolExecutor(workers) as pool:
        for i, (volume, _) in enumerate(pool.map(harmonise, paths, chunksize=4)):
            volumes[i] = volume
    return volumes


class ScanDataset(torch.utils.data.Dataset):
    """(scan with a channel axis, float32) and its regional SUVR targets."""

    def __init__(self, volumes: np.ndarray, targets: np.ndarray):
        assert len(volumes) == len(targets)
        self.volumes, self.targets = volumes, targets.astype(np.float32)

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.volumes[i].astype(np.float32))[None], torch.from_numpy(self.targets[i])


class PairDataset(torch.utils.data.Dataset):
    """Two scans of the same participant (earlier, later) and their targets, for the paired-scan
    loss. `participants` holds each participant's row numbers in date order (2+ scans each);
    `draw` picks a new random pair per participant, once per pass."""

    def __init__(self, volumes: np.ndarray, targets: np.ndarray, participants: list[np.ndarray]):
        self.volumes, self.targets, self.participants = volumes, targets.astype(np.float32), participants
        self.pairs: list[tuple[int, int]] = []

    def draw(self, rng: np.random.Generator) -> None:
        self.pairs = [tuple(rows[np.sort(rng.choice(len(rows), 2, replace=False))])
                      for rows in self.participants]

    def __len__(self) -> int:
        return len(self.participants)

    def __getitem__(self, k: int) -> tuple[torch.Tensor, ...]:
        earlier, later = self.pairs[k]
        scan = lambda i: torch.from_numpy(self.volumes[i].astype(np.float32))[None]
        return (scan(earlier), scan(later), torch.from_numpy(self.targets[earlier]),
                torch.from_numpy(self.targets[later]))


def _rotation(angles: torch.Tensor) -> torch.Tensor:
    """(B, 3) angles in radians -> (B, 3, 3) rotation matrices (about x, then y, then z)."""
    c, s = torch.cos(angles), torch.sin(angles)
    one, zero = torch.ones_like(c[:, 0]), torch.zeros_like(c[:, 0])
    rx = torch.stack([one, zero, zero, zero, c[:, 0], -s[:, 0], zero, s[:, 0], c[:, 0]], 1).view(-1, 3, 3)
    ry = torch.stack([c[:, 1], zero, s[:, 1], zero, one, zero, -s[:, 1], zero, c[:, 1]], 1).view(-1, 3, 3)
    rz = torch.stack([c[:, 2], -s[:, 2], zero, s[:, 2], c[:, 2], zero, zero, zero, one], 1).view(-1, 3, 3)
    return rz @ ry @ rx


def rigid_transform(batch: torch.Tensor, angles_deg: torch.Tensor, shifts_mm: torch.Tensor) -> torch.Tensor:
    """Rotate about the box centre and shift (mm, along x, y, z of the box) each scan in a batch.

    batch has shape (B, 1, X, Y, Z). grid_sample works in normalised coordinates (-1..1 per
    axis, listed in reverse axis order), so the rotation is conjugated with the box's half-extents
    to stay rigid in mm. The output at position p takes the input at R^-1 (p - shift).
    """
    half_mm = torch.tensor([(n - 1) / 2 * VOXEL_MM for n in batch.shape[2:]], device=batch.device)
    inverse = _rotation(torch.deg2rad(angles_deg)).transpose(1, 2)  # rotation inverse = transpose
    theta_xyz = inverse / half_mm[:, None] * half_mm[None, :]  # S^-1 R^-1 S (normalised coordinates)
    offset_xyz = -(inverse @ shifts_mm[..., None])[..., 0] / half_mm  # S^-1 R^-1 (-shift)
    order = [2, 1, 0]  # grid coordinates are (z, y, x) for a (X, Y, Z) tensor
    theta = torch.cat([theta_xyz[:, order][:, :, order], offset_xyz[:, order, None]], dim=2)
    grid = F.affine_grid(theta, list(batch.shape), align_corners=True)
    return F.grid_sample(batch, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def _smooth(volume: torch.Tensor, sigma_mm: float) -> torch.Tensor:
    """Gaussian smoothing of one (1, X, Y, Z) volume, separably along each axis."""
    sigma = sigma_mm / VOXEL_MM
    radius = max(1, math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, device=volume.device, dtype=volume.dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    out = volume[None]  # (1, 1, X, Y, Z)
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = len(kernel)
        padding = [0, 0, 0]
        padding[axis] = radius
        out = F.conv3d(out, kernel.view(shape), padding=padding)
    return out[0]


def augment(batch: torch.Tensor, generator: torch.Generator | None = None,
            strength: float = 1.0) -> torch.Tensor:
    """Random rigid transform, smoothing, intensity scaling and noise for a (B, 1, X, Y, Z) batch.

    strength multiplies the ranges of rotation, smoothing, intensity scaling and noise. Shifts
    stay as they are: the box leaves little room around the head.
    """
    n, device = len(batch), batch.device

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
        return low + (high - low) * torch.rand(*shape, generator=generator, device=device)

    max_angle = MAX_ROTATION_DEG * strength
    angles = uniform(-max_angle, max_angle, n, 3)
    shifts = uniform(-1, 1, n, 3) * torch.tensor(MAX_SHIFT_MM, device=device)
    out = rigid_transform(batch, angles, shifts)
    sigmas = uniform(0, MAX_SMOOTHING_SIGMA_MM * strength, n)
    out = torch.stack([_smooth(volume, float(sigma)) if sigma > 0.3 else volume
                       for volume, sigma in zip(out, sigmas)])
    low, high = (1 + (bound - 1) * strength for bound in INTENSITY_SCALE)
    out = out * uniform(low, high, n)[:, None, None, None, None]
    noise_sd = uniform(0, MAX_NOISE_SD * strength, n)[:, None, None, None, None]
    return out + noise_sd * torch.randn(out.shape, generator=generator, device=device)
