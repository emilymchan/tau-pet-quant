"""Evaluate a trained model; prints aggregates and saves tables to derived/runs/<run_name>/.

ADNI validation (default) during development. The ADNI test split and A4 are refused unless
--final is given, so they are only used for the final results.

    ~/script_templates/slurm_direct_run.sh scripts/slurm/gpu_test.json scripts/evaluate.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs \
        --args --run-name resnet18_scratch
"""

import argparse
import os

import pandas as pd

from taupet.config import derived_dir
from taupet.data import REGIONS, load_volumes, scan_table
from taupet.evaluation import (agreement_table, annualised_change, load_model,
                               positivity_agreement, predict)
from taupet.jobs import log_to, remove_empty_results_folder
from taupet.targets import COMPOSITES, add_composites

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--split", default="validation", choices=["validation", "test", "a4"])
parser.add_argument("--final", action="store_true", help="required for the ADNI test split and A4")
parser.add_argument("--copies", type=int, default=0,
                    help="average over this many augmented copies (8 for the main model); also saves their spread")
args, _ = parser.parse_known_args()  # ignores the results folder slurm_direct_run.sh passes first
if args.split != "validation" and not args.final:
    raise SystemExit(f"--split {args.split} is for final results only; add --final to confirm.")

run_dir = derived_dir() / "runs" / args.run_name
log_to(run_dir / f"evaluate_{args.split}.log")  # the job log is overwritten by the next evaluation
workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
checkpoint = run_dir / "final.pt" if (run_dir / "final.pt").exists() else run_dir / "best.pt"  # final.pt: --all-data runs
model, mean, sd = load_model(str(checkpoint), "cuda")
pd.set_option("display.width", 160)


def evaluate(table: pd.DataFrame, label: str) -> pd.DataFrame:
    predicted = predict(model, mean, sd, load_volumes(list(table["raw_path"]), workers), "cuda", copies=args.copies)
    results = agreement_table(predicted, table)
    summary = pd.concat([results.loc[REGIONS].mean().rename("all regions (mean)"), results.loc[list(COMPOSITES)].T], axis=1).T
    print(f"\n=== {label}: {len(table)} scans, {table['ID'].nunique()} participants")
    print(summary.round(3).to_string())
    return predicted


table = scan_table("A4") if args.split == "a4" else scan_table("ADNI", (args.split,))
predicted = evaluate(table, args.split)

with_composites = {name: add_composites(frame[REGIONS]) for name, frame in
                   (("model", predicted), ("pipeline", table.reset_index(drop=True)))}
print(f"\npositivity (meta-temporal > threshold): "
      f"{positivity_agreement(with_composites['model']['temporal_meta'], with_composites['pipeline']['temporal_meta'])}")

dated = {name: frame.assign(ID=table["ID"].to_numpy(), scan_date=table["scan_date"].to_numpy())
         for name, frame in with_composites.items()}
change = {name: annualised_change(frame, list(COMPOSITES)) for name, frame in dated.items()}
if len(change["model"]) >= 3:
    print(f"\n=== annualised change, {len(change['model'])} participants with 2+ scans (SUVR per year)")
    change_table = pd.DataFrame({c: {"mae": (change["model"][c] - change["pipeline"][c]).abs().mean(),
                                     "r": change["model"][c].corr(change["pipeline"][c]),
                                     "pipeline_sd": change["pipeline"][c].std()} for c in COMPOSITES}).T
    print(change_table.round(4).to_string())

# Reference points (validation only): predicting the training mean, and the training error
if args.split == "validation":
    train = scan_table("ADNI", ("train",))
    # A constant prediction has no correlation or ICC, so only its error is shown.
    mean_only = add_composites(pd.DataFrame([train[REGIONS].mean()] * len(table), columns=REGIONS))
    error = (mean_only - add_composites(table[REGIONS]).reset_index(drop=True)).abs().mean()
    print(f"\npredicting the training mean: MAE regions {error[REGIONS].mean():.3f}, "
          f"temporal_meta {error['temporal_meta']:.3f}")
    evaluate(train, "train, unaugmented (to compare with validation: is the network too small?)")

out = pd.concat([table[["ID", "scan_date"]].reset_index(drop=True), predicted], axis=1)  # IDs first
out.to_csv(run_dir / f"predictions_{args.split}.csv", index=False)  # derived folder: holds IDs
print(f"\nsaved predictions_{args.split}.csv in the run folder", flush=True)
remove_empty_results_folder()
