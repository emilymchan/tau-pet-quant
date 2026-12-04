"""Train a regional SUVR model on ADNI train, select it on ADNI validation (never test or A4).

Targets are the 68 DK regional SUVRs, standardised per region with the training set's mean and
SD (stored in the checkpoint). Loss: Huber on standardised targets. Each epoch ends with the
validation error in SUVR units, for the regions and for our composites computed from the
predicted regions; the checkpoint with the lowest mean regional error is kept.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from taupet.data import REGIONS, ScanDataset, augment, load_volumes, scan_table
from taupet.models import ResNet18Regressor
from taupet.targets import add_composites


@dataclass
class Config:
    run_name: str
    epochs: int = 50
    batch_size: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    huber_delta: float = 1.0  # in units of each region's training SD
    max_scans: int | None = None  # use only the first scans of each split (quick test runs)
    pretrained: str | None = None  # path to pretrained weights (e.g. MedicalNet); None = from scratch
    seed: int = 0


def validation_errors(predicted: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Mean absolute error in SUVR: averaged over regions, and per composite."""
    frames = [add_composites(pd.DataFrame(values, columns=REGIONS)) for values in (predicted, true)]
    errors = {"regions": float(np.abs(predicted - true).mean())}
    for name in frames[0].columns.difference(REGIONS):
        errors[name] = float((frames[0][name] - frames[1][name]).abs().mean())
    return errors


def run(config: Config, out_dir: Path) -> None:
    torch.manual_seed(config.seed)
    device = "cuda"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

    tables = {split: scan_table("ADNI", (split,))[: config.max_scans] for split in ("train", "validation")}
    start = time.time()
    volumes = {split: load_volumes(list(table["raw_path"]), workers) for split, table in tables.items()}
    print(f"loaded {sum(len(v) for v in volumes.values())} scans in {time.time() - start:.0f} s", flush=True)

    targets = {split: table[REGIONS].to_numpy(np.float32) for split, table in tables.items()}
    mean, sd = targets["train"].mean(axis=0), targets["train"].std(axis=0)
    loaders = {split: torch.utils.data.DataLoader(
        ScanDataset(volumes[split], (targets[split] - mean) / sd), batch_size=config.batch_size,
        shuffle=split == "train", num_workers=2, pin_memory=True, drop_last=split == "train")
        for split in tables}

    model = ResNet18Regressor(len(REGIONS))
    if config.pretrained:
        loaded, total = model.load_pretrained(config.pretrained)
        print(f"pretrained weights: loaded {loaded} of {total} tensors", flush=True)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs * len(loaders["train"]))
    loss_fn = torch.nn.HuberLoss(delta=config.huber_delta)
    best, history = float("inf"), []

    for epoch in range(1, config.epochs + 1):
        model.train()
        start, losses = time.time(), []
        for scans, standardised in loaders["train"]:
            scans, standardised = augment(scans.to(device, non_blocking=True)), standardised.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(scans).float(), standardised)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        train_seconds = time.time() - start

        model.eval()
        predicted, validation_losses = [], []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for scans, standardised in loaders["validation"]:
                output = model(scans.to(device)).float()
                validation_losses.append(loss_fn(output, standardised.to(device)).item())
                predicted.append(output.cpu().numpy())
        errors = validation_errors(np.concatenate(predicted) * sd + mean, targets["validation"])

        # Same loss as in training, so the two can be compared (training uses augmented scans).
        history.append({"epoch": epoch, "train_loss": np.mean(losses),
                        "validation_loss": np.mean(validation_losses), **errors})
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(f"epoch {epoch}: train loss {np.mean(losses):.4f}, validation loss "
              f"{np.mean(validation_losses):.4f}, {train_seconds:.0f} s "
              f"({train_seconds / len(losses):.2f} s/batch), peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB; validation MAE regions "
              f"{errors['regions']:.4f}, temporal_meta {errors['temporal_meta']:.4f}", flush=True)
        if errors["regions"] < best:
            best = errors["regions"]
            torch.save({"model": model.state_dict(), "mean": mean, "sd": sd, "epoch": epoch,
                        "config": asdict(config), "validation_errors": errors}, out_dir / "best.pt")
            (out_dir / "best_validation.json").write_text(json.dumps({"epoch": epoch, **errors}, indent=1))
    print(f"best validation MAE (regions): {best:.4f}", flush=True)
