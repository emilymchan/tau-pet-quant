"""Run the harmonisation on every target scan and save only a small check table per cohort
(derived/harmonise_qc_<cohort>.csv). No images are saved. For ADNI, also check that the
sessions holding the raw PET as both .nii and .nii.gz have identical voxels.

Run as a batch job; the log holds aggregate counts only:
    ~/script_templates/slurm_direct_run.sh scripts/slurm/cpu_job.json scripts/harmonise_qc.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs
"""

import os
from concurrent.futures import ProcessPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

from taupet.config import derived_dir
from taupet.harmonise import harmonise
from taupet.inventory import load_scan_table
from taupet.jobs import remove_empty_results_folder
from taupet.reporting import quantiles
from taupet.targets import load_targets


def checks(path: str) -> dict:
    try:
        return harmonise(path)[1]
    except Exception as error:  # report and continue; a single bad file shouldn't stop the job
        return {"error": type(error).__name__}


def nii_copy_identical(gz_path: str) -> bool:
    """Does the uncompressed .nii next to this .nii.gz hold the same voxels?"""
    compressed = np.asanyarray(nib.load(gz_path).dataobj)
    plain = np.asanyarray(nib.load(gz_path.removesuffix(".gz")).dataobj)
    return compressed.shape == plain.shape and np.array_equal(compressed, plain)


if __name__ == "__main__":
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    with ProcessPoolExecutor(workers) as pool:
        for cohort in ("ADNI", "A4"):
            targets = load_targets(cohort)
            results = pd.DataFrame(list(pool.map(checks, targets["raw_path"], chunksize=8)))
            qc = pd.concat([targets[["scan_dir", "include"]].reset_index(drop=True), results], axis=1)
            qc.to_csv(derived_dir() / f"harmonise_qc_{cohort}.csv", index=False)

            errors = qc["error"].notna().sum() if "error" in qc else 0
            print(f"\n{cohort}: {len(qc)} scans, {errors} failed", flush=True)
            for column in ("head_mean_raw", "head_median", "head_kept"):
                print(f"  {column}: {quantiles(qc[column].dropna(), 3)}", flush=True)
            print(f"  head_kept below 0.95: {(qc['head_kept'] < 0.95).sum()}", flush=True)

            if cohort == "ADNI":
                scans = load_scan_table("ADNI")
                pairs = scans.loc[scans["n_raw_files"] == 2, "raw_path"]
                same = list(pool.map(nii_copy_identical, pairs))
                print(f"  .nii and .nii.gz identical: {sum(same)} of {len(same)} sessions", flush=True)

    remove_empty_results_folder()
