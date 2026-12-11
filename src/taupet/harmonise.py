"""PET-only harmonisation, computed on the fly (nothing is saved to disk).

For each raw PET scan:
1. Find the head: voxels above HEAD_FRACTION x the 99th percentile of the image.
2. Resample in one step onto a fixed box: 1.5 mm voxels, 160 x 160 x 128 (240 x 240 x 192 mm),
   RAS orientation. Left-right and front-back, the box is centred on the head. Top-bottom, its
   top sits TOP_MARGIN_MM above the top of the head: centring on the head's mean would let the
   neck (included in many A4 scans) pull the box down and cut off the top of the brain.
   The file's affine handles the different grids and orientations. Linear interpolation;
   outside the original image is 0.
3. Divide by the median of the head voxels in the box.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

VOXEL_MM = 1.5
BOX_SHAPE = (160, 160, 128)  # 192 mm high: TOP_MARGIN_MM above the head, about 172 mm below its
# top (room for the cerebellum, the reference region, in large heads). 128 = whole 16-voxel patches. No depth cut: ADNI images end
# below the true scalp, so their depth can't be matched against A4 (see docs/findings.md).
HEAD_FRACTION = 0.1
# Room above the detected top of the head: the faint scalp lies above it, and vertical shift
# augmentation (about ±10 mm) must not push the top of the cortex out of the box.
TOP_MARGIN_MM = 20.0


def box_affine(centre_mm: np.ndarray) -> np.ndarray:
    """RAS affine of the output box, with the box centre at ``centre_mm`` (scanner coordinates)."""
    affine = np.diag([VOXEL_MM, VOXEL_MM, VOXEL_MM, 1.0])
    affine[:3, 3] = centre_mm - (np.array(BOX_SHAPE) - 1) / 2 * VOXEL_MM
    return affine


def place_box(data: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Head mask, box centre (scanner mm), head top (mm) and head threshold of an image (steps 1-2).
    Also used to place the template atlas in the box (taupet.atlas)."""
    threshold = HEAD_FRACTION * np.percentile(data, 99)
    head = data > threshold
    head_mm = nib.affines.apply_affine(affine, np.argwhere(head))  # scanner coordinates
    centre = head_mm.mean(axis=0)
    top = np.percentile(head_mm[:, 2], 99.9)  # top of the head; percentile ignores stray voxels
    centre[2] = top + TOP_MARGIN_MM - (BOX_SHAPE[2] - 1) / 2 * VOXEL_MM
    return head, centre, float(top), float(threshold)


def harmonise(path: str | Path) -> tuple[np.ndarray, dict[str, float]]:
    """Harmonised volume (float32, BOX_SHAPE) and check values for one raw PET file."""
    image = nib.funcs.squeeze_image(nib.load(str(path)))  # a few ADNI files are stored 4D (..., 1)
    data = image.get_fdata(dtype=np.float32)
    head, centre, top, threshold = place_box(data, image.affine)
    box = resample_from_to(image, (BOX_SHAPE, box_affine(centre)), order=1, cval=0.0)
    volume = box.get_fdata(dtype=np.float32)
    head_in_box = volume > threshold
    median = float(np.median(volume[head_in_box]))

    voxel_ml = abs(np.linalg.det(image.affine[:3, :3])) / 1000
    checks = {
        "head_mean_raw": float(data[head].mean()),  # ADNI should be about 1 (ADNI's own scaling)
        "head_median": median,
        # Head volume inside the box / in the original. Approximate (resampling blurs the edge);
        # values clearly below 1 mean the box cut part of the head off.
        "head_kept": float(head_in_box.sum() * VOXEL_MM**3 / 1000 / (head.sum() * voxel_ml)),
        "centre_x": float(centre[0]), "centre_y": float(centre[1]), "centre_z": float(centre[2]),
    }
    # Head size per axis in mm inside the box (1st to 99th percentile of head voxel positions).
    # Measured in the box so shoulders in long A4 scans don't count. A wrong voxel size in the
    # header shows up as an implausibly large or small head.
    box_head = np.argwhere(head_in_box) * VOXEL_MM
    size = np.percentile(box_head, 99, axis=0) - np.percentile(box_head, 1, axis=0)
    checks |= {"head_size_x": float(size[0]), "head_size_y": float(size[1]), "head_size_z": float(size[2])}
    # How far the original image reaches below the top of the head (mm).
    corners = np.array(np.meshgrid(*[[0, n - 1] for n in data.shape], indexing="ij")).reshape(3, -1).T
    image_bottom = nib.affines.apply_affine(image.affine, corners)[:, 2].min()
    checks["coverage_depth"] = float(top - image_bottom)
    return volume / median, checks
