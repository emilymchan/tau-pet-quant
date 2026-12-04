"""Is `*_INFCER_masked_mean.csv` the reference-region (inferior cerebellum) mean?

For a few random included scans per cohort: the T1-space PET before (`*_flirtT1reg`) and after
(`*_flirtT1reg_INFCER_SUVR`) division by the reference gives the reference value the pipeline
used (their voxel ratio). Compare it with the number in the masked-mean CSV. Prints the CSV
layout and comparisons only, no IDs.

    ~/script_templates/slurm_direct_run.sh scripts/slurm/test.json scripts/check_masked_mean.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs
"""

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from taupet.jobs import remove_empty_results_folder
from taupet.reporting import mask_ids
from taupet.targets import load_targets

N_SCANS = 5


def only(scan: Path, pattern: str) -> Path:
    matches = sorted(scan.glob(pattern))
    assert len(matches) == 1, f"{len(matches)} files for {mask_ids(pattern)}"
    return matches[0]


for cohort in ("ADNI", "A4"):
    targets = load_targets(cohort)
    print(f"\n=== {cohort}")
    for n, scan_dir in enumerate(targets.loc[targets["include"], "scan_dir"].sample(N_SCANS, random_state=0), 1):
        scan = Path(scan_dir)
        uptake = nib.load(only(scan, "sub-*_pet-AV1451_flirtT1reg.nii*")).get_fdata()
        suvr = nib.load(only(scan, "sub-*_pet-AV1451_flirtT1reg_INFCER_SUVR.nii*")).get_fdata()
        # The file holds a single number and no header row.
        table = pd.read_csv(only(scan, "sub-*_pet-AV1451_flirtT1reg_INFCER_masked_mean.csv"), header=None)
        if n == 1:
            print(f"masked_mean CSV: shape {table.shape}, columns {[mask_ids(c) for c in table.columns]}")
        numbers = table.select_dtypes("number").to_numpy().ravel()

        inside = suvr > 0.1
        ratio = uptake[inside] / suvr[inside]
        reference = np.median(ratio)
        spread = (np.percentile(ratio, 99) - np.percentile(ratio, 1)) / reference
        closest = numbers[np.argmin(np.abs(numbers - reference))] if numbers.size else np.nan
        print(f"scan {n}: uptake/SUVR is constant within {spread:.1e} (relative); "
              f"{numbers.size} number(s) in the CSV; closest / reference = {closest / reference:.6f}")

remove_empty_results_folder()
