"""Predict each cross-validation fold's held-out scans again with that fold's saved model, averaging
over augmented copies of each scan; writes runs/<out>/fold<k>/predictions_validation.csv, which
compare_runs.py --split cv reads like a trained run. One GPU job for all folds:

    ~/script_templates/slurm_direct_run.sh scripts/slurm/gpu_test.json scripts/predict_cv.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs \
        --args --run resnet18_cv --copies 8 --out resnet18_cv_tta8
"""

import argparse
import os

import pandas as pd

from taupet.config import derived_dir
from taupet.data import load_volumes, scan_table
from taupet.evaluation import load_model, predict
from taupet.jobs import remove_empty_results_folder
from taupet.splits import N_FOLDS, load_folds

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True)
parser.add_argument("--copies", type=int, required=True)
parser.add_argument("--out", required=True)
args, _ = parser.parse_known_args()  # ignores the results folder slurm_direct_run.sh passes first

runs = derived_dir() / "runs"
workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
table = scan_table("ADNI", ("train", "validation"))
fold_of = table["ID"].map(load_folds())
for fold in range(N_FOLDS):
    held_out = table[fold_of == fold].reset_index(drop=True)
    model, mean, sd = load_model(str(runs / args.run / f"fold{fold}" / "best.pt"), "cuda")
    predicted = predict(model, mean, sd, load_volumes(list(held_out["raw_path"]), workers), "cuda",
                        copies=args.copies, seed=fold)
    out_dir = runs / args.out / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([held_out[["ID", "scan_date"]], predicted], axis=1).to_csv(  # IDs: derived folder only
        out_dir / "predictions_validation.csv", index=False)
    print(f"fold {fold}: {len(held_out)} scans, {args.copies} augmented copies each", flush=True)
remove_empty_results_folder()
