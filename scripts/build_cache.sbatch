#!/bin/bash
# Rebuild the cached scan and file tables for both cohorts (see taupet.inventory).
# Usage: sbatch scripts/build_cache.sbatch   (log: derived folder, aggregate counts only)
#SBATCH --job-name=taupet_cache
#SBATCH --partition=cpu_p
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/lustre/groups/iml/projects/emily/tau-pet-quant/derived/build_cache_%j.log

/ictstr01/groups/iml/emily.chan/tools/apps/miniforge/envs/tau-quant/bin/python - <<'EOF'
import time
from taupet.inventory import load_file_table, load_scan_table

for cohort in ("ADNI", "A4"):
    start = time.time()
    scans = load_scan_table(cohort, rebuild=True)
    print(f"{cohort}: scan table {len(scans)} scans, {scans['usable'].sum()} usable "
          f"({time.time() - start:.0f}s)", flush=True)
    start = time.time()
    files = load_file_table(cohort, rebuild=True)
    print(f"{cohort}: file table {len(files)} files ({time.time() - start:.0f}s)", flush=True)
EOF
