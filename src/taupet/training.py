"""Train a regional SUVR model on ADNI train, select it on ADNI validation (never test or A4).

With ``all_data`` (final model), train + validation are all used for training, for a fixed number
of epochs, and the last epoch is saved as final.pt (no selection, no held-out predictions).
With ``fold`` set, train + validation are pooled and split into cross-validation folds instead:
the model trains on the other folds and is selected on this one. Either way, the selected
model's predictions for the held-out scans are saved as predictions_validation.csv.

Targets are the 68 DK regional SUVRs, standardised per region with the training set's mean and
SD (stored in the checkpoint). Loss: Huber on standardised targets. Each epoch ends with the
validation error in SUVR units, for the regions and for our composites computed from the
predicted regions; the checkpoint with the lowest mean regional error is kept (over trained
regions only, if some are held out: readout="template", see taupet.atlas). Also logged:
the change between each validation participant's first and last scan (the paired-scan loss on
it, and the correlation of annualised meta-temporal change), and all validation predictions per
epoch (validation_by_epoch.npy), so other ways of choosing the epoch can be tried afterwards.

Resuming: every ``checkpoint_minutes`` the full training state is saved to last.pt. Submitting
the same command again continues after the last saved epoch (at most that many minutes of work
are lost); last.pt is deleted once training finishes.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from taupet.atlas import describe, dk_in_box, sample_unions, touching
from taupet.data import REGIONS, PairDataset, ScanDataset, augment, load_volumes, scan_table
from taupet.models import ResNet18Regressor, ViTRegressor
from taupet.splits import load_folds
from taupet.targets import add_composites


@dataclass
class Config:
    run_name: str
    arch: str = "resnet18"  # "resnet18" or "vit3dino" (3DINO ViT-L; needs --pretrained weights)
    epochs: int = 100
    batch_size: int = 8
    learning_rate: float = 3e-4
    backbone_learning_rate: float | None = None  # ViT only: None = learning_rate; 0 = frozen
    warmup_epochs: int = 0  # learning rate rises linearly over these passes, then cosine decay
    weight_decay: float = 1e-4
    augment_strength: float = 1.0  # multiplies the augmentation ranges (see data.augment)
    huber_delta: float = 1.0  # in units of each region's training SD
    pair_weight: float = 0.0  # weight of the paired-scan (change) loss; 0 = off
    readout: str = "learned"  # ViT: "learned" (one free query per region) or "template" (taupet.atlas)
    held_out_regions: tuple[str, ...] = ()  # template readout: regions left out of the loss and selection
    union_queries: int = 0  # template readout: random unions of touching trained regions per batch
    max_scans: int | None = None  # use only the first scans of each split (quick test runs)
    pretrained: str | None = None  # path to pretrained weights (e.g. MedicalNet); None = from scratch
    seed: int = 0
    fold: int | None = None  # cross-validation fold held out; None = the fixed validation split
    all_data: bool = False  # final model: all ADNI train + validation, fixed epochs, last kept (final.pt)
    checkpoint_minutes: float = 15.0  # how often to save last.pt (not part of the setting)


def validation_errors(predicted: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """Mean absolute error in SUVR: averaged over regions, and per composite."""
    frames = [add_composites(pd.DataFrame(values, columns=REGIONS)) for values in (predicted, true)]
    errors = {"regions": float(np.abs(predicted - true).mean())}
    for name in frames[0].columns.difference(REGIONS):
        errors[name] = float((frames[0][name] - frames[1][name]).abs().mean())
    return errors


def with_followup(table: pd.DataFrame) -> list[np.ndarray]:
    """Row positions of each participant with 2+ scans, sorted by scan date."""
    dates = table["scan_date"].to_numpy()
    return [rows[np.argsort(dates[rows])] for rows in table.groupby("ID").indices.values() if len(rows) >= 2]


def change_agreement(predicted: np.ndarray, true: np.ndarray, table: pd.DataFrame) -> float:
    """Correlation of predicted and true annualised meta-temporal change, first to last scan."""
    meta = [add_composites(pd.DataFrame(v, columns=REGIONS))["temporal_meta"].to_numpy()
            for v in (predicted, true)]
    pairs = np.array([[rows[0], rows[-1]] for rows in with_followup(table)], dtype=int).reshape(-1, 2)
    years = (table["scan_date"].to_numpy()[pairs[:, 1]] - table["scan_date"].to_numpy()[pairs[:, 0]]) \
        / np.timedelta64(1, "D") / 365.25
    change = [(m[pairs[:, 1]] - m[pairs[:, 0]]) / years for m in meta]
    return float(np.corrcoef(*change)[0, 1])


def training_tables(config: Config) -> dict[str, pd.DataFrame]:
    """Training and held-out scans: the fixed split, or a cross-validation fold."""
    if config.all_data and config.fold is not None:
        raise SystemExit("all_data and fold exclude each other")
    if config.all_data:  # final model: nothing held out
        tables = {"train": scan_table("ADNI", ("train", "validation"))}
    elif config.fold is None:
        tables = {split: scan_table("ADNI", (split,)) for split in ("train", "validation")}
    else:
        pool = scan_table("ADNI", ("train", "validation"))
        held_out = pool["ID"].map(load_folds()) == config.fold
        tables = {"train": pool[~held_out], "validation": pool[held_out]}
    return {split: table[: config.max_scans].reset_index(drop=True) for split, table in tables.items()}


def _predict(model: torch.nn.Module, loader, loss_fn, device: str) -> tuple[np.ndarray, float]:
    """Standardised predictions and mean loss over a loader (no augmentation)."""
    model.eval()
    predicted, losses = [], []
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for scans, standardised in loader:
            output = model(scans.to(device)).float()
            losses.append(loss_fn(output, standardised.to(device)).item())
            predicted.append(output.cpu().numpy())
    return np.concatenate(predicted), float(np.mean(losses))


LAST = "last.pt"


def input_scale(volumes: np.ndarray) -> float:
    """Fixed ViT input scale: the median over scans of each scan's 99.95th percentile, so a
    typical scan spans 3DINO's input range while every scan gets the same factor."""
    return float(np.median([np.percentile(volume, 99.95) for volume in volumes]))


def parameter_groups(model: torch.nn.Module, config: Config) -> list[dict]:
    """One group with the main learning rate; for the ViT, the pretrained backbone gets its own
    learning rate (backbone_learning_rate), and 0 freezes it."""
    if config.arch != "vit3dino" or config.backbone_learning_rate is None:
        return [{"params": list(model.parameters())}]
    backbone = list(model.backbone.parameters())
    rest = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    if config.backbone_learning_rate == 0:
        model.backbone.requires_grad_(False)
        model.frozen = True
        return [{"params": rest}]
    return [{"params": backbone, "lr": config.backbone_learning_rate}, {"params": rest}]


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    """Learning-rate factor: linear rise over `warmup` steps, then cosine decay to 0 at `total`
    (with warmup=0, the same as CosineAnnealingLR)."""
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def _setting(config: Config) -> dict:
    """The config fields that define a run; a resumed run must match them."""
    return {k: v for k, v in asdict(config).items() if k != "checkpoint_minutes"}


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler, config: Config, epoch: int, best: float, history: list[dict]) -> None:
    """Full training state after ``epoch``. Written to a temporary file and then renamed, so a
    job killed while saving never leaves a broken checkpoint."""
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "setting": _setting(config), "epoch": epoch,
             "best": best, "history": history, "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler, config: Config) -> tuple[int, float, list[dict]]:
    """Restore the state saved by ``save_checkpoint``; returns (epoch, best, history)."""
    state = torch.load(path, map_location="cpu", weights_only=False)  # our own file
    if state["setting"] != _setting(config):
        raise SystemExit(f"{path} was saved with different settings:\n{state['setting']}\n"
                         "Use a new run name, or delete the folder to start again.")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["epoch"], state["best"], state["history"]


def run(config: Config, out_dir: Path) -> None:
    torch.manual_seed(config.seed)
    device = "cuda"
    out_dir.mkdir(parents=True, exist_ok=True)
    last = out_dir / LAST
    finished = out_dir / ("final.pt" if config.all_data else "predictions_validation.csv")
    if finished.exists() and not last.exists():
        raise SystemExit(f"{out_dir} holds a finished run; use a new run name.")
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

    tables = training_tables(config)
    held_out = "validation" in tables  # False for the final model (all_data): no selection
    print(f"training on {tables['train']['ID'].nunique()} participants, "
          + (f"selecting on {tables['validation']['ID'].nunique()}" if held_out else
             f"nothing held out: {config.epochs} epochs, last kept"), flush=True)
    start = time.time()
    volumes = {split: load_volumes(list(table["raw_path"]), workers) for split, table in tables.items()}
    print(f"loaded {sum(len(v) for v in volumes.values())} scans in {time.time() - start:.0f} s", flush=True)

    targets = {split: table[REGIONS].to_numpy(np.float32) for split, table in tables.items()}
    # Trained regions: all but the held-out ones, which the template readout predicts without
    # ever seeing them in the loss or in the choice of epoch.
    trained = np.array([region not in config.held_out_regions for region in REGIONS])
    if config.held_out_regions and (config.readout != "template" or not set(config.held_out_regions) <= set(REGIONS)):
        raise SystemExit("held_out_regions needs readout='template' and DK region names")
    trained_gpu = torch.tensor(trained, device=device)
    if config.readout == "template":  # one scale for all regions: an unseen region has no own mean and SD
        mean = np.full(len(REGIONS), targets["train"][:, trained].mean(), dtype=np.float32)
        sd = np.full(len(REGIONS), targets["train"][:, trained].std(), dtype=np.float32)
    else:
        mean, sd = targets["train"].mean(axis=0), targets["train"].std(axis=0)
    loaders = {split: torch.utils.data.DataLoader(
        ScanDataset(volumes[split], (targets[split] - mean) / sd), batch_size=config.batch_size,
        shuffle=split == "train", num_workers=2, pin_memory=True, drop_last=split == "train")
        for split in tables}

    # Change between two scans of one participant, per region, in units of the SD of
    # first-to-last differences in the training scans. Logged on validation every epoch.
    # Paired-scan loss (pair_weight > 0): extra training batches of two scans per participant,
    # scored on the predicted vs true change.
    standardised_train = (targets["train"] - mean) / sd
    participants = with_followup(tables["train"])
    difference_sd = torch.tensor(np.std([standardised_train[rows[-1]] - standardised_train[rows[0]]
                                         for rows in participants], axis=0), device=device)
    if held_out:
        first_last = np.array([[rows[0], rows[-1]] for rows in with_followup(tables["validation"])],
                              dtype=int).reshape(-1, 2)
        validation_change = torch.tensor((targets["validation"][first_last[:, 1]] - targets["validation"][
            first_last[:, 0]]) / sd, device=device) / difference_sd
    pairs, pair_loader = None, None
    if config.pair_weight > 0:
        pairs = PairDataset(volumes["train"], standardised_train, participants)
        pair_loader = torch.utils.data.DataLoader(pairs, batch_size=config.batch_size // 2, shuffle=True,
                                                  num_workers=2, pin_memory=True, drop_last=True)
        print(f"paired-scan loss: {len(participants)} participants with 2+ scans, "
              f"{len(pair_loader)} pair batches per pass", flush=True)
    steps_per_pass = len(loaders["train"]) + (len(pair_loader) if pair_loader else 0)

    if config.union_queries and config.readout != "template":
        raise SystemExit("union_queries needs readout='template'")
    if config.readout == "template":
        if config.arch != "vit3dino":
            raise SystemExit("the template readout needs arch='vit3dino'")
        labels, label_ids = dk_in_box()
        label_ids = [label_ids[region] for region in REGIONS]
        model = ViTRegressor(len(REGIONS), torch.tensor(describe(labels, label_ids)))
        if config.union_queries:  # unions of trained regions only (docs: region_queries_spec.md, section 6)
            near = touching(labels, label_ids) & trained[:, None] & trained[None, :]
            region_voxels = np.array([(labels == label).sum() for label in label_ids], dtype=float)
    else:
        model = {"resnet18": ResNet18Regressor, "vit3dino": ViTRegressor}[config.arch](len(REGIONS))
    if config.pretrained:
        loaded, total = model.load_pretrained(config.pretrained)
        print(f"pretrained weights: loaded {loaded} of {total} tensors", flush=True)
    model = model.to(device)
    if config.arch == "vit3dino":
        model.input_scale.fill_(input_scale(volumes["train"]))
        print(f"input scale (median of training scans' 99.95th percentiles): "
              f"{model.input_scale.item():.3f}", flush=True)
    optimizer = torch.optim.AdamW(parameter_groups(model, config), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, partial(
        warmup_cosine, warmup=config.warmup_epochs * steps_per_pass, total=config.epochs * steps_per_pass))
    loss_fn = torch.nn.HuberLoss(delta=config.huber_delta)
    best, history, done = float("inf"), [], 0
    if last.exists():
        done, best, history = load_checkpoint(last, model, optimizer, scheduler, config)
        if (out_dir / "best_validation.json").exists():  # best.pt may be from after the checkpoint
            saved = json.loads((out_dir / "best_validation.json").read_text())
            best = min(best, saved.get("selection", saved["regions"]))  # runs before held-out regions: "regions"
        print(f"resuming after epoch {done} (from {LAST})", flush=True)
    # Validation predictions after every epoch (epochs x scans x regions), so measures that are
    # not used for selection, such as change agreement, can be followed over training.
    by_epoch_path = out_dir / "validation_by_epoch.npy"
    by_epoch = list(np.load(by_epoch_path)[:done]) if done and held_out else []
    last_saved = time.time()

    for epoch in range(done + 1, config.epochs + 1):
        model.train()
        start, losses, change_losses = time.time(), [], []
        kinds = ["scans"] * len(loaders["train"])
        if pairs is not None:
            rng = np.random.default_rng((config.seed, epoch))  # same pairs if a run is resumed
            pairs.draw(rng)
            kinds += ["pairs"] * len(pair_loader)
            rng.shuffle(kinds)
            pair_batches = iter(pair_loader)
        scan_batches = iter(loaders["train"])
        union_rng = np.random.default_rng((config.seed, epoch, 1))  # same unions if a run is resumed
        for kind in kinds:
            if kind == "scans":
                scans, standardised = next(scan_batches)
            else:
                earlier, later, target_earlier, target_later = next(pair_batches)
                n = len(earlier)
                scans, standardised = torch.cat([earlier, later]), torch.cat([target_earlier, target_later])
            scans = augment(scans.to(device, non_blocking=True), strength=config.augment_strength)
            standardised = standardised.to(device)
            if config.union_queries:  # regions and unions together; union target = volume-weighted mean
                unions = torch.tensor(sample_unions(near, region_voxels, config.union_queries, union_rng),
                                      dtype=torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    everything = model(scans, torch.cat([model.descriptions, unions @ model.descriptions])).float()
                predicted = everything[:, :len(REGIONS)]
                loss = loss_fn(torch.cat([predicted[:, trained_gpu], everything[:, len(REGIONS):]], dim=1),
                               torch.cat([standardised[:, trained_gpu], standardised @ unions.T], dim=1))
            else:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    predicted = model(scans).float()
                loss = loss_fn(predicted[:, trained_gpu], standardised[:, trained_gpu])
            losses.append(loss.item())
            if kind == "pairs":
                change_loss = loss_fn(((predicted[n:] - predicted[:n]) / difference_sd)[:, trained_gpu],
                                      ((standardised[n:] - standardised[:n]) / difference_sd)[:, trained_gpu])
                change_losses.append(change_loss.item())
                loss = loss + config.pair_weight * change_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
        train_seconds = time.time() - start
        if not held_out:  # final model: training loss only
            history.append({"epoch": epoch, "train_loss": np.mean(losses)})
            pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
            print(f"epoch {epoch}: train loss {np.mean(losses):.4f}, {train_seconds:.0f} s", flush=True)
            if time.time() - last_saved > config.checkpoint_minutes * 60 and epoch < config.epochs:
                save_checkpoint(last, model, optimizer, scheduler, config, epoch, best, history)
                last_saved = time.time()
            continue

        predicted, validation_loss = _predict(model, loaders["validation"], loss_fn, device)
        errors = validation_errors(predicted * sd + mean, targets["validation"])
        # Epoch choice: mean regional error over trained regions (= errors["regions"] if none held out)
        errors["selection"] = float(np.abs(predicted * sd + mean - targets["validation"])[:, trained].mean())
        predicted_change = torch.tensor(predicted[first_last[:, 1]] - predicted[first_last[:, 0]],
                                        device=device) / difference_sd
        validation_change_loss = loss_fn(predicted_change, validation_change).item()
        validation_change_r = change_agreement(predicted * sd + mean, targets["validation"], tables["validation"])
        by_epoch.append((predicted * sd + mean).astype(np.float32))
        np.save(by_epoch_path, np.stack(by_epoch))

        # Same loss as in training, so the two can be compared (training uses augmented scans).
        history.append({"epoch": epoch, "train_loss": np.mean(losses),
                        "validation_loss": validation_loss, **errors,
                        "validation_change_loss": validation_change_loss,
                        "validation_change_r": validation_change_r})
        if change_losses:  # per-scan train loss above stays comparable with other runs
            history[-1]["train_change_loss"] = np.mean(change_losses)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        print(f"epoch {epoch}: train loss {np.mean(losses):.4f}, validation loss "
              f"{validation_loss:.4f}, {train_seconds:.0f} s "
              f"({train_seconds / len(losses):.2f} s/batch), peak GPU memory "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB; validation MAE regions "
              f"{errors['regions']:.4f}, temporal_meta {errors['temporal_meta']:.4f}; validation change "
              f"loss {validation_change_loss:.4f}, r {validation_change_r:.3f}"
              + (f"; train change loss {np.mean(change_losses):.4f}" if change_losses else ""), flush=True)
        if errors["selection"] < best:
            best = errors["selection"]
            torch.save({"model": model.state_dict(), "mean": mean, "sd": sd, "epoch": epoch,
                        "config": asdict(config), "validation_errors": errors}, out_dir / "best.pt")
            (out_dir / "best_validation.json").write_text(json.dumps({"epoch": epoch, **errors}, indent=1))
        if time.time() - last_saved > config.checkpoint_minutes * 60 and epoch < config.epochs:
            save_checkpoint(last, model, optimizer, scheduler, config, epoch, best, history)
            last_saved = time.time()
    if not held_out:
        torch.save({"model": model.state_dict(), "mean": mean, "sd": sd, "epoch": config.epochs,
                    "config": asdict(config)}, out_dir / "final.pt")
        last.unlink(missing_ok=True)
        return
    print(f"best validation MAE (trained regions): {best:.4f}", flush=True)

    # Predictions of the selected model for the held-out scans; IDs first (derived folder only)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device, weights_only=False)["model"])
    predicted, _ = _predict(model, loaders["validation"], loss_fn, device)
    keys = tables["validation"][["ID", "scan_date"]]
    pd.concat([keys, pd.DataFrame(predicted * sd + mean, columns=REGIONS)], axis=1).to_csv(
        out_dir / "predictions_validation.csv", index=False)
    last.unlink(missing_ok=True)  # training finished: only best.pt is kept
