"""Rebuild the cached scan and file tables for both cohorts (see taupet.inventory).

Run as a batch job; the log holds aggregate counts only:
    ~/script_templates/slurm_direct_run.sh scripts/slurm/cpu_job.json scripts/build_cache.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs
"""

import time

from taupet.inventory import load_file_table, load_scan_table
from taupet.jobs import remove_empty_results_folder

for cohort in ("ADNI", "A4"):
    start = time.time()
    scans = load_scan_table(cohort, rebuild=True)
    print(f"{cohort}: scan table {len(scans)} scans, {scans['usable'].sum()} usable "
          f"({time.time() - start:.0f}s)", flush=True)
    start = time.time()
    files = load_file_table(cohort, rebuild=True)
    print(f"{cohort}: file table {len(files)} files ({time.time() - start:.0f}s)", flush=True)

remove_empty_results_folder()
