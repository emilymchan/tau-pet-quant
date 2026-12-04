"""Check the training data path on a GPU node: start-up time and memory for loading harmonised
scans, one augmented batch on the GPU, and whether PyTorch sees the GPU. Prints aggregates only.

    ~/script_templates/slurm_direct_run.sh scripts/slurm/gpu_test.json scripts/check_data_loading.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs
"""

import os
import time

import torch

from taupet.data import REGIONS, ScanDataset, augment, load_volumes, scan_table
from taupet.jobs import remove_empty_results_folder

N_SCANS, BATCH_SIZE = 40, 4

print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}", flush=True)
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

table = scan_table("ADNI", splits=("train",))
workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
start = time.time()
volumes = load_volumes(list(table["raw_path"][:N_SCANS]), workers)
seconds = time.time() - start
print(f"loaded {N_SCANS} scans with {workers} workers in {seconds:.0f} s "
      f"({volumes.nbytes / 1e9:.2f} GB in memory)", flush=True)
train_and_validation = len(scan_table("ADNI", splits=("train", "validation")))
print(f"estimate for train + validation ({train_and_validation} scans): "
      f"{seconds / N_SCANS * train_and_validation / 60:.0f} min, "
      f"{volumes.nbytes / N_SCANS * train_and_validation / 1e9:.1f} GB", flush=True)

dataset = ScanDataset(volumes, table[REGIONS].to_numpy()[:N_SCANS])
loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
# The first GPU call includes one-off CUDA start-up, so time it separately from later batches.
for i, (scans, targets) in enumerate(loader):
    start = time.time()
    augmented = augment(scans.to(device))
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"batch {i + 1}: augmented {tuple(augmented.shape)} on {device} in {time.time() - start:.2f} s; "
          f"targets {tuple(targets.shape)}; finite: {bool(torch.isfinite(augmented).all())}", flush=True)
    if i == 4:
        break

remove_empty_results_folder()
