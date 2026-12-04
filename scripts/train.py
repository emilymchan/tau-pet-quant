"""Train a model as a batch job; checkpoints and a small log go to derived/runs/<run_name>/.

Short test run (few scans, 2 epochs; checks memory and speed):
    ~/script_templates/slurm_direct_run.sh scripts/slurm/gpu_test.json scripts/train.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs \
        --args --run-name test --max-scans 40 --epochs 2
"""

import argparse

from taupet.config import derived_dir
from taupet.training import Config, run

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--epochs", type=int, default=Config.epochs)
parser.add_argument("--batch-size", type=int, default=Config.batch_size)
parser.add_argument("--learning-rate", type=float, default=Config.learning_rate)
parser.add_argument("--max-scans", type=int, default=None)
args, _ = parser.parse_known_args()  # ignores the results folder slurm_direct_run.sh passes first

config = Config(run_name=args.run_name, epochs=args.epochs, batch_size=args.batch_size,
                learning_rate=args.learning_rate, max_scans=args.max_scans)
print(config, flush=True)
run(config, derived_dir() / "runs" / config.run_name)
