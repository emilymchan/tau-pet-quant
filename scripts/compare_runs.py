"""95% bootstrap intervals for saved predictions, and for the difference between two runs.

Reads predictions_<split>.csv of each run (written by evaluate.py or train.py), so it needs no
GPU. With --split cv, it joins the five folds' held-out predictions (runs/<run>/fold<k>/), which
together cover every ADNI train + validation participant once.
Participants are resampled, and every run uses the same draws, so the interval for the
difference accounts for both models being tested on the same people. Appends to
derived/runs/bootstrap_<split>.log.

    ~/script_templates/slurm_direct_run.sh scripts/slurm/test.json scripts/compare_runs.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs \
        --args --runs resnet18_scratch resnet18_medicalnet
"""

import argparse

import numpy as np
import pandas as pd

from taupet.config import derived_dir
from taupet.data import REGIONS, scan_table
from taupet.evaluation import annualised_change, bootstrap, icc_a1, positivity_agreement
from taupet.jobs import log_to, remove_empty_results_folder
from taupet.splits import N_FOLDS
from taupet.targets import COMPOSITES, add_composites

parser = argparse.ArgumentParser()
parser.add_argument("--runs", nargs="+", required=True, help="the difference is last minus first")
parser.add_argument("--split", default="validation", choices=["validation", "cv", "test", "a4"])
parser.add_argument("--draws", type=int, default=2000)
parser.add_argument("--keep", help="CSV of ID, scan_date: only these scans (sensitivity analyses)")
args, _ = parser.parse_known_args()  # ignores the results folder slurm_direct_run.sh passes first

runs_dir = derived_dir() / "runs"
log_to(runs_dir / f"bootstrap_{args.split}.log")
if args.split == "a4":
    table = scan_table("A4")
else:
    table = scan_table("ADNI", ("train", "validation") if args.split == "cv" else (args.split,))
full_size = len(table)
if args.keep:
    keep = pd.read_csv(args.keep, dtype={"ID": str}, parse_dates=["scan_date"])[["ID", "scan_date"]]
    table = table.merge(keep, on=["ID", "scan_date"]).reset_index(drop=True)
columns = [*REGIONS, *COMPOSITES]
position = {column: i for i, column in enumerate(columns)}
meta = position["temporal_meta"]


def with_change(values: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Regions and composites as an array (one row per scan), and annualised change per participant."""
    values = add_composites(values[REGIONS].reset_index(drop=True))
    dated = values.assign(ID=table["ID"].to_numpy(), scan_date=table["scan_date"].to_numpy())
    return values[columns].to_numpy(), annualised_change(dated, list(COMPOSITES))


true, true_change = with_change(table)
predicted = {}
for run in args.runs:
    files = (sorted((runs_dir / run).glob("fold*/predictions_validation.csv")) if args.split == "cv"
             else [runs_dir / run / f"predictions_{args.split}.csv"])
    if args.split == "cv" and len(files) != N_FOLDS:
        raise SystemExit(f"{run}: found {len(files)} of {N_FOLDS} folds")
    saved = pd.concat([pd.read_csv(f, dtype={"ID": str}, parse_dates=["scan_date"]) for f in files])
    aligned = table[["ID", "scan_date"]].merge(saved, on=["ID", "scan_date"], how="left", validate="1:1")
    if len(saved) != full_size or aligned[REGIONS].isna().any().any():
        raise SystemExit(f"{run}: saved predictions do not match the current scan table")
    predicted[run] = with_change(aligned)

rows_of = table.groupby("ID").indices  # participant -> row positions


def measures(values: np.ndarray, change: pd.DataFrame, rows: np.ndarray, changed: list) -> dict[str, float]:
    p, t = values[rows], true[rows]
    out = {f"icc {c}": icc_a1(p[:, position[c]], t[:, position[c]]) for c in COMPOSITES}
    out["icc regions (mean)"] = float(np.mean([icc_a1(p[:, i], t[:, i]) for i in range(len(REGIONS))]))
    out["mae temporal_meta"] = float(np.abs(p[:, meta] - t[:, meta]).mean())
    out["kappa positivity"] = positivity_agreement(pd.Series(p[:, meta]), pd.Series(t[:, meta]))["kappa"]
    for c in COMPOSITES:
        out[f"change r {c}"] = float(np.corrcoef(change.loc[changed, c], true_change.loc[changed, c])[0, 1])
    return out


def all_runs(drawn: np.ndarray) -> dict[str, float]:
    rows = np.concatenate([rows_of[participant] for participant in drawn])
    changed = [participant for participant in drawn if participant in true_change.index]
    return {f"{run}|{name}": value for run, (values, change) in predicted.items()
            for name, value in measures(values, change, rows, changed).items()}


estimate = all_runs(table["ID"].unique())
draws = bootstrap(table["ID"], all_runs, n_draws=args.draws)
names = [key.split("|", 1)[1] for key in estimate if key.startswith(f"{args.runs[0]}|")]
groups = list(args.runs)
if len(args.runs) > 1:
    first, last = args.runs[0], args.runs[-1]
    groups.append(f"{last} - {first}")
    for name in names:
        estimate[f"{groups[-1]}|{name}"] = estimate[f"{last}|{name}"] - estimate[f"{first}|{name}"]
        draws[f"{groups[-1]}|{name}"] = draws[f"{last}|{name}"] - draws[f"{first}|{name}"]

low, high = draws.quantile(0.025), draws.quantile(0.975)  # NaN draws (e.g. no positives) are skipped
report = pd.DataFrame({group: {name: f"{estimate[k]:.3f} [{low[k]:.3f}, {high[k]:.3f}]"
                               for name in names for k in [f"{group}|{name}"]} for group in groups})
print(f"\n=== {args.split}{f' (only scans in {args.keep})' if args.keep else ''}: {len(table)} scans, {table['ID'].nunique()} participants "
      f"({len(true_change)} with 2+ scans); {args.draws} draws of participants; estimate [95% interval]")
pd.set_option("display.width", 250)
print(report.to_string(), flush=True)
remove_empty_results_folder()
