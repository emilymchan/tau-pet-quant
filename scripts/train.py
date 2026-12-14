"""Train a model as a batch job; checkpoints and a small log go to derived/runs/<run_name>/.

Cross-validation: one job per fold (0-4), each writes to derived/runs/<run_name>/fold<k>/:
    ... --args --run-name resnet18_cv --fold 0

Resuming: if a job stops early (time limit, node failure), submit the same command again; it
continues from the last saved state (runs/<run_name>/last.pt, saved every 15 minutes).

Short test run (few scans, 2 epochs; checks memory and speed):
    ~/script_templates/slurm_direct_run.sh scripts/slurm/gpu_test.json scripts/train.py \
        --conda-env tau-quant --log /lustre/groups/iml/projects/emily/tau-pet-quant/derived/jobs \
        --args --run-name test --max-scans 40 --epochs 2
"""

import argparse

from taupet.config import derived_dir
from taupet.jobs import log_to, remove_empty_results_folder
from taupet.training import Config, run

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True)
parser.add_argument("--arch", default=Config.arch, choices=["resnet18", "vit3dino"])
parser.add_argument("--epochs", type=int, default=Config.epochs)
parser.add_argument("--batch-size", type=int, default=Config.batch_size)
parser.add_argument("--learning-rate", type=float, default=Config.learning_rate)
parser.add_argument("--backbone-learning-rate", type=float, default=None,
                    help="ViT only: learning rate of the pretrained backbone (0 = frozen)")
parser.add_argument("--warmup-epochs", type=int, default=Config.warmup_epochs)
parser.add_argument("--pair-weight", type=float, default=Config.pair_weight,
                    help="weight of the paired-scan (change) loss; 0 = off")
parser.add_argument("--readout", default=Config.readout, choices=["learned", "template"],
                    help="ViT: one learned query per region, or queries from template masks (taupet.atlas)")
parser.add_argument("--held-out-regions", nargs="*", default=[],
                    help="template readout: DK regions (e.g. lparahippocampal) left out of training")
parser.add_argument("--union-queries", type=int, default=Config.union_queries,
                    help="template readout: random unions of touching trained regions per batch (0 = off)")
parser.add_argument("--weight-decay", type=float, default=Config.weight_decay)
parser.add_argument("--augment-strength", type=float, default=Config.augment_strength)
parser.add_argument("--max-scans", type=int, default=None)
parser.add_argument("--fold", type=int, default=None, help="cross-validation fold to hold out (0-4)")
parser.add_argument("--all-data", action="store_true",
                    help="final model: train on all ADNI train + validation, fixed epochs, keep the last (final.pt)")
parser.add_argument("--checkpoint-minutes", type=float, default=Config.checkpoint_minutes)
parser.add_argument("--pretrained", default=None, help="path to pretrained weights (MedicalNet for resnet18, 3DINO for vit3dino)")
args, _ = parser.parse_known_args()  # ignores the results folder slurm_direct_run.sh passes first

config = Config(run_name=args.run_name, arch=args.arch, epochs=args.epochs, batch_size=args.batch_size,
                learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                backbone_learning_rate=args.backbone_learning_rate, warmup_epochs=args.warmup_epochs,
                pair_weight=args.pair_weight, readout=args.readout,
                held_out_regions=tuple(args.held_out_regions), union_queries=args.union_queries,
                augment_strength=args.augment_strength, max_scans=args.max_scans,
                pretrained=args.pretrained, fold=args.fold, all_data=args.all_data,
                checkpoint_minutes=args.checkpoint_minutes)
run_dir = derived_dir() / "runs" / config.run_name
if config.fold is not None:
    run_dir = run_dir / f"fold{config.fold}"
log_to(run_dir / "train.log")  # the job log is overwritten by the next train.py job
print(config, flush=True)
run(config, run_dir)
remove_empty_results_folder()
