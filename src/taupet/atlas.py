"""Template-space atlas regions placed in our box, and described for the region-query readout.

Scans are never registered. Instead, the atlas is moved once into the box, as if the template
were a scan: the MNI152 head template goes through the harmonisation rule (taupet.harmonise:
centred left-right and front-back, head top TOP_MARGIN_MM below the box top), and the atlas labels
move with it. This places each region where it lies in an average head; the model has to find it
in each scan (overlay check against the mean ADNI scan: docs/findings.md).

Each region is then described by fixed 3D Fourier features (sin and cos of the position along
random directions, wavelengths 30-240 mm) averaged over the region's voxels. Nearby or overlapping
regions get similar descriptions, so a network that turns descriptions into queries can be asked
about regions it never saw in training. The features are damped as if the mask had been smoothed
with a Gaussian of SMOOTHING_MM, to allow for person-to-person spread around the template.

Files (derived/atlases/): MNI152NLin6Asym T1w head template (TemplateFlow) and FreeSurfer 7.4.1's
MNI152 template labels (cvs_avg35_inMNI152; FreeSurfer Software License).
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage

from taupet.config import derived_dir
from taupet.harmonise import BOX_SHAPE, VOXEL_MM, box_affine, place_box

TEMPLATE = "tpl-MNI152NLin6Asym_res-01_T1w.nii.gz"
DK_LABELS = "freesurfer/subjects/cvs_avg35_inMNI152/mri/aparc+aseg.mgz"
LUT = "freesurfer/FreeSurferColorLUT.txt"
CEREBELLUM_CORTEX = (8, 47)  # FreeSurfer labels, left and right
SMOOTHING_MM = 12.0
N_FREQUENCIES = 64
WAVELENGTHS_MM = (240.0, 30.0)


def labels_in_box(labels: nib.Nifti1Image, template: nib.Nifti1Image) -> np.ndarray:
    """Atlas labels resampled into the box placed on ``template`` by the harmonisation rule."""
    _, centre, _, _ = place_box(template.get_fdata(dtype=np.float32), template.affine)
    box = resample_from_to(labels, (BOX_SHAPE, box_affine(centre)), order=0, cval=0)
    return np.asarray(box.dataobj).astype(np.int32)


def dk_label_ids(lut_path: Path) -> dict[str, int]:
    """Our DK region names (e.g. 'lentorhinal') -> FreeSurfer aparc+aseg label numbers."""
    ids = {}
    for line in lut_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].startswith(("ctx-lh-", "ctx-rh-")):
            number, name = int(parts[0]), parts[1]
            if 1000 < number < 1036 or 2000 < number < 2036:  # DK (aparc), not Destrieux
                ids[name[4] + name[7:]] = number
    return ids


def frequencies(seed: int = 0) -> np.ndarray:
    """Fixed angular frequency vectors (per mm): random directions, wavelengths spread evenly
    on a log scale between WAVELENGTHS_MM."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(N_FREQUENCIES, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    wavelengths = np.geomspace(*WAVELENGTHS_MM, N_FREQUENCIES)
    return directions * (2 * np.pi / wavelengths)[:, None]


def describe(labels: np.ndarray, ids: list[int]) -> np.ndarray:
    """Description of each region (rows in the order of ``ids``): mean over its voxels of sin and
    cos of the frequencies, damped for SMOOTHING_MM. Positions in mm from the box centre."""
    omega = frequencies()
    damping = np.exp(-0.5 * (SMOOTHING_MM * np.linalg.norm(omega, axis=1)) ** 2)
    rows = []
    for label in ids:
        voxels = np.argwhere(labels == label)
        if len(voxels) == 0:
            raise ValueError(f"label {label} not in the box")
        phase = ((voxels - (np.array(labels.shape) - 1) / 2) * VOXEL_MM) @ omega.T
        rows.append(np.concatenate([np.sin(phase).mean(axis=0), np.cos(phase).mean(axis=0)]) * np.tile(damping, 2))
    return np.array(rows, dtype=np.float32)


def touching(labels: np.ndarray, ids: list[int]) -> np.ndarray:
    """Which regions touch (within one voxel): symmetric boolean matrix in the order of ``ids``."""
    index = {label: i for i, label in enumerate(ids)}
    near = np.zeros((len(ids), len(ids)), dtype=bool)
    for i, label in enumerate(ids):
        for other in np.unique(labels[ndimage.binary_dilation(labels == label)]):
            if other in index and other != label:
                near[i, index[other]] = True
    return near | near.T


def sample_unions(near: np.ndarray, volumes: np.ndarray, n: int, rng: np.random.Generator,
                  max_regions: int = 4) -> np.ndarray:
    """``n`` random unions of 2 to ``max_regions`` touching regions, grown from a random start by
    adding random neighbours. Returns weights (n, regions): each union's regions weighted by
    volume, rows summing to 1, so weights @ descriptions describes the union's voxels and
    weights @ values is its volume-weighted mean. Only regions with a neighbour in ``near`` are
    used (set rows and columns of left-out regions to False)."""
    starts = np.flatnonzero(near.any(axis=1))
    weights = np.zeros((n, len(volumes)))
    for row in weights:
        members, size = [rng.choice(starts)], rng.integers(2, max_regions + 1)
        while len(members) < size:
            candidates = np.setdiff1d(np.flatnonzero(near[members].any(axis=0)), members)
            if len(candidates) == 0:
                break
            members.append(rng.choice(candidates))
        row[members] = volumes[members]
    return weights / weights.sum(axis=1, keepdims=True)


def dk_in_box(atlas_dir: Path | None = None) -> tuple[np.ndarray, dict[str, int]]:
    """FreeSurfer's MNI152 DK labels in the box, and our region names -> label numbers."""
    atlas_dir = atlas_dir or derived_dir() / "atlases"
    labels = labels_in_box(nib.load(str(atlas_dir / DK_LABELS)), nib.load(str(atlas_dir / TEMPLATE)))
    return labels, dk_label_ids(atlas_dir / LUT)
