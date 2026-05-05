#!/usr/bin/env python
"""Unified training script for U-Net / cGAN / Diffusion downscaling models.

Usage examples:
    python scripts/train.py --config scripts/configs/unet.yaml
    python scripts/train.py --config scripts/configs/cgan.yaml --scale 8 --variable temp
    python scripts/train.py --config scripts/configs/diffusion.yaml --resume checkpoints/run_xyz/epoch_050.pt
    python scripts/train.py --config scripts/configs/unet.yaml --debug
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure `scripts/` is importable whether we run from the repo root or scripts/
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.models import build_model
from scripts.dataset import AORCDataset

log = logging.getLogger("train")

# ═════════════════════════════════════════════════════════════════════════════
# Configuration
# ═════════════════════════════════════════════════════════════════════════════


def _deep_update(base: dict, overrides: dict) -> dict:
    """Recursively merge *overrides* into *base* (mutating *base*)."""
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(args: argparse.Namespace) -> dict:
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.variable:
        cfg.setdefault("training", {})["variable"] = args.variable
    if args.scale:
        cfg.setdefault("training", {})["scale"] = args.scale
    if args.batch_size:
        cfg.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr:
        cfg.setdefault("training", {})["lr"] = args.lr
    if args.epochs:
        cfg.setdefault("training", {})["num_epochs"] = args.epochs
    if args.no_wandb:
        cfg.setdefault("logging", {})["wandb"] = False
    if args.debug:
        cfg.setdefault("training", {})["batch_size"] = 2
        cfg.setdefault("training", {})["num_epochs"] = 1
        cfg.setdefault("logging", {})["wandb"] = False
    return cfg


# ═════════════════════════════════════════════════════════════════════════════
# Checkpoint helpers
# ═════════════════════════════════════════════════════════════════════════════


def save_checkpoint(
    model, optimizer, scheduler, epoch, config, val_metrics, best_val, tag
):
    ckpt_dir = Path(config.get("checkpoints", {}).get("dir", "checkpoints"))
    run_name = config.get("logging", {}).get("run_name", "run")
    out_dir = ckpt_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.pt"

    state = {
        "epoch": epoch,
        "config": config,
        "val_metrics": val_metrics,
        "best_val_metric": best_val,
    }

    if hasattr(model, "opt_G"):
        state["model_state_dict"] = {
            "generator": model.generator.state_dict(),
            "discriminator": model.discriminator.state_dict(),
        }
        state["optimizer_state_dict"] = {
            "G": model.opt_G.state_dict(),
            "D": model.opt_D.state_dict(),
        }
    else:
        state["model_state_dict"] = model.state_dict()
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()

    torch.save(state, path)
    log.info("Saved checkpoint → %s", path)

    keep_n = config.get("checkpoints", {}).get("keep_best_n", 3)
    _prune_old_checkpoints(out_dir, keep_n, keep_tags={"best"})


def _prune_old_checkpoints(ckpt_dir: Path, keep_n: int, keep_tags: set[str]):
    """Delete old epoch_* checkpoints, keeping the *keep_n* most recent."""
    epoch_ckpts = sorted(
        [p for p in ckpt_dir.glob("epoch_*.pt")],
        key=lambda p: p.stat().st_mtime,
    )
    to_delete = epoch_ckpts[: max(0, len(epoch_ckpts) - keep_n)]
    for p in to_delete:
        p.unlink()
        log.info("Pruned old checkpoint %s", p.name)


def load_checkpoint(path: str, model, optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if hasattr(model, "opt_G"):
        model.generator.load_state_dict(ckpt["model_state_dict"]["generator"])
        model.discriminator.load_state_dict(
            ckpt["model_state_dict"]["discriminator"])
        model.opt_G.load_state_dict(ckpt["optimizer_state_dict"]["G"])
        model.opt_D.load_state_dict(ckpt["optimizer_state_dict"]["D"])
    else:
        model.load_state_dict(ckpt["model_state_dict"])
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt.get("epoch", 0), ckpt.get("best_val_metric", float("inf"))


# ═════════════════════════════════════════════════════════════════════════════
# Validation
# ═════════════════════════════════════════════════════════════════════════════


def _flatten_batch(raw_batch: dict, variable: str, device: torch.device) -> dict:
    """AORCDataset returns ``{var: {input, target, …}}``.  Unwrap the
    single variable and move tensors to *device*."""
    inner = raw_batch[variable]
    return {k: v.to(device, non_blocking=True)
            for k, v in inner.items() if isinstance(v, torch.Tensor)}


@torch.no_grad()
def validate(model, val_loader, device, config, max_batches: int | None = None):
    model.eval()
    variable = config.get("training", {}).get("variable", "precip")
    rmses, maes, biases = [], [], []
    for i, raw_batch in enumerate(val_loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = _flatten_batch(raw_batch, variable, device)
        y_pred = model.get_prediction(batch)
        y_true = batch["y"]
        rmse_v = torch.sqrt(F.mse_loss(y_pred, y_true)).item()
        mae_v  = F.l1_loss(y_pred, y_true).item()
        bias_v = (y_pred - y_true).mean().item()
        import math
        if math.isfinite(rmse_v) and math.isfinite(mae_v):
            rmses.append(rmse_v)
            maes.append(mae_v)
            biases.append(bias_v)
        else:
            log.warning("Non-finite val metrics at batch %d — skipping sample.", i)
    return {
        "rmse": float(np.mean(rmses)),
        "mae":  float(np.mean(maes)),
        "bias": float(np.mean(biases)),
    }


# ═════════════════════════════════════════════════════════════════════════════
# Sample visualisation
# ═════════════════════════════════════════════════════════════════════════════


# Module-level cache: (id(val_ds), variable) -> chosen val-sample index.
# Populated on first call so the chosen frame is stable across epochs
# and the (somewhat expensive) scan only happens once per run.
_SANITY_IDX_CACHE: dict[tuple[int, str], int] = {}


def _pick_sanity_sample_idx(val_ds, variable: str) -> int:
    """Pick a val-sample index for the sanity-check visualisation.

    For ``precip`` we must avoid dry frames (otherwise every panel is a
    uniform coloured square).  Dry frames have near-zero spatial standard
    deviation in the stored log1p-normalised data, so we scan the split
    and pick the frame with the largest std — guaranteed to be wet.

    For other variables (``temp``, ``humidity``) there is no analogous
    failure mode, so we keep the legacy behaviour (index 0).
    """
    if variable != "precip":
        return 0

    key = (id(val_ds), variable)
    if key in _SANITY_IDX_CACHE:
        return _SANITY_IDX_CACHE[key]

    raw = val_ds.data["precip"]                 # zarr array, (N, 512, 512)
    n = len(val_ds)
    # Scan up to 200 evenly-spaced candidates to keep I/O bounded even on
    # large val splits; for a typical split this covers it exhaustively.
    max_scan = min(n, 200)
    scan_idx = np.linspace(0, n - 1, max_scan, dtype=int)
    stds = np.array(
        [float(np.asarray(raw[int(i)]).std()) for i in scan_idx],
        dtype=np.float32,
    )
    best = int(scan_idx[int(np.argmax(stds))])
    _SANITY_IDX_CACHE[key] = best
    log.info(
        "Sanity-check frame for precip: val idx %d  (std=%.4f, scanned %d/%d)",
        best, float(stds.max()), max_scan, n,
    )
    return best


def log_sample_images(
    model, val_loader, device, variable, epoch, wandb_on, run_name,
):
    """Save a 4-panel visualisation (y_hat, y_pred, y_true, |error|) to disk
    and optionally to W&B.  For precip we pick a guaranteed-wet frame (see
    ``_pick_sanity_sample_idx``); for other variables we use val sample 0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from torch.utils.data._utils.collate import default_collate

    model.eval()
    val_ds = val_loader.dataset
    pick_idx = _pick_sanity_sample_idx(val_ds, variable)
    raw_batch = default_collate([val_ds[pick_idx]])
    batch = _flatten_batch(raw_batch, variable, device)

    with torch.no_grad():
        y_pred_full = model.get_prediction(batch)

    def _np(t):
        return t[0, 0].cpu().float().numpy()

    yh = _np(batch["y_hat"])
    yp = _np(y_pred_full)
    yt = _np(batch["y"])
    err = np.abs(yp - yt)

    vmin, vmax = float(yt.min()), float(yt.max())

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle(
        f"Epoch {epoch} \u2014 {variable} (normalised space) "
        f"\u2014 val idx {pick_idx}",
        fontsize=13, y=1.01,
    )
    panels = [
        (yh, "Bicubic baseline (y_hat)", "YlGnBu", vmin, vmax),
        (yp, "U-Net prediction (y_pred)", "YlGnBu", vmin, vmax),
        (yt, "Ground truth (y_true)", "YlGnBu", vmin, vmax),
        (err, "|y_pred \u2212 y_true|", "hot", 0, float(err.max())),
    ]
    for ax, (field, title, cmap, lo, hi) in zip(axes, panels):
        im = ax.imshow(field, cmap=cmap, vmin=lo, vmax=hi, origin="upper")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    out_dir = Path("eval_results/sanity_checks")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{run_name}_epoch{epoch:03d}.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info("Saved sample image \u2192 %s", save_path)

    if wandb_on:
        import wandb
        wandb.log({"val/sample_images": wandb.Image(fig)}, step=epoch)

    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# Training
# ═════════════════════════════════════════════════════════════════════════════


def train(args: argparse.Namespace) -> None:
    config = load_config(args)
    tc = config.get("training", {})
    mc = config.get("model", {})
    dc = config.get("data", {})
    lc = config.get("logging", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ── Data ─────────────────────────────────────────────────────────────
    mode = mc.get("mode", "residual")
    variable = tc.get("variable", "precip")
    scale = tc.get("scale", 4)
    augment = dc.get("augment", True)
    processed_dir = dc.get("processed_dir", "processed/")

    max_train    = dc.get("max_train_samples", None)
    target_scale = tc.get("target_scale", None)
    train_ds = AORCDataset(
        processed_dir, "train", [variable], scale,
        mode=mode, augment=augment, max_samples=max_train,
        target_scale=target_scale,
    )
    val_ds = AORCDataset(
        processed_dir, "val", [variable], scale,
        mode=mode, augment=False, max_samples=None,
        target_scale=target_scale,
    )

    bs = tc.get("batch_size", 8)
    nw = dc.get("num_workers", 4)
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True,
        num_workers=nw, pin_memory=True, drop_last=True,
        persistent_workers=(nw > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=nw, pin_memory=True,
        persistent_workers=(nw > 0),
    )
    log.info("Train samples: %d   Val samples: %d", len(train_ds), len(val_ds))

    # ── Model ────────────────────────────────────────────────────────────
    model = build_model(config)
    model = model.to(device)
    has_own_step = getattr(model, "has_own_training_step", False)

    # ── Optimizer & scheduler ────────────────────────────────────────────
    optimizer: torch.optim.Optimizer | None = None
    scheduler = None
    num_epochs = tc.get("num_epochs", 100)

    if not has_own_step:
        optimizer = torch.optim.Adam(model.parameters(), lr=tc.get("lr", 1e-4))
        warmup = tc.get("warmup_epochs", 5)
        sched_main = CosineAnnealingLR(optimizer, T_max=max(num_epochs - warmup, 1))
        if warmup > 0:
            sched_warmup = LinearLR(
                optimizer, start_factor=1e-2, total_iters=warmup)
            scheduler = SequentialLR(
                optimizer, [sched_warmup, sched_main], milestones=[warmup])
        else:
            scheduler = sched_main

    # ── AMP ──────────────────────────────────────────────────────────────
    use_amp = tc.get("mixed_precision", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ── Gradient accumulation ─────────────────────────────────────────────
    accum_steps = max(1, tc.get("grad_accumulation_steps", 1))

    # ── Weights & Biases ─────────────────────────────────────────────────
    wandb_on = lc.get("wandb", False)
    if wandb_on:
        try:
            import wandb
            wandb.init(
                entity=lc.get("entity", "anonymous"),
                project=lc.get("project", "aorc_downscaling"),
                name=lc.get("run_name", None),
                config=config,
            )
        except Exception as exc:
            log.warning("wandb init failed: %s — continuing without it", exc)
            wandb_on = False

    # ── Resume ───────────────────────────────────────────────────────────
    start_epoch = 0
    best_val = float("inf")
    if args.resume:
        start_epoch, best_val = load_checkpoint(
            args.resume, model, optimizer, scheduler, device)
        start_epoch += 1
        log.info("Resumed from epoch %d (best_val=%.5f)", start_epoch - 1, best_val)

    # ── Debug mode ───────────────────────────────────────────────────────
    debug_max_steps = 2 if args.debug else None

    # ── Main loop ────────────────────────────────────────────────────────
    global_step = start_epoch * len(train_loader)
    log.info(
        "Starting training — epochs %d→%d  (grad_accum=%d, effective_bs=%d)",
        start_epoch, num_epochs, accum_steps, bs * accum_steps,
    )

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_losses: list[float] = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)
        for step_i, raw_batch in enumerate(pbar):
            # AORCDataset returns {var: {input, target, y, ...}} — unwrap
            batch = _flatten_batch(raw_batch, variable, device)

            # True at the last micro-batch of each accumulation window
            is_accum_boundary = (
                (step_i + 1) % accum_steps == 0
                or (step_i + 1 == len(train_loader))
            )

            if has_own_step:
                # cGAN manages its own optimizers — no accumulation support
                losses = model.training_step(
                    batch, scaler=scaler if use_amp else None,
                    use_amp=use_amp)
                scaler.update()
            else:
                # Zero grads at the start of each accumulation window
                if step_i % accum_steps == 0:
                    optimizer.zero_grad()

                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(batch)
                    losses = model.compute_loss(batch, pred)

                # Divide by accum_steps so the gradient is an average over
                # the full effective batch, matching single-step semantics
                scaler.scale(losses["total"] / accum_steps).backward()

                if is_accum_boundary:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()

            loss_val = losses["total"].item()
            import math as _math
            if not _math.isfinite(loss_val):
                log.warning("Non-finite loss=%.4f at step %d — skipping update.", loss_val, step_i)
                if not has_own_step:
                    optimizer.zero_grad()
                    scaler.update()
                global_step += 1
                continue
            epoch_losses.append(loss_val)
            pbar.set_postfix(loss=f"{loss_val:.4f}")

            if wandb_on and global_step % 50 == 0:
                import wandb
                wandb.log(
                    {f"train/{k}": v.item() if hasattr(v, "item") else v
                     for k, v in losses.items()},
                    step=global_step,
                )
            global_step += 1

            if debug_max_steps is not None and step_i + 1 >= debug_max_steps:
                break

        if scheduler is not None:
            scheduler.step()

        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        log.info("Epoch %d  avg_loss=%.5f", epoch, avg_loss)

        # ── Validation ───────────────────────────────────────────────────
        val_every = tc.get("val_every_n_epochs", 5)
        max_val_batches = tc.get("max_val_batches", None)
        val_metrics = {}
        if (epoch + 1) % val_every == 0 or epoch == num_epochs - 1 or args.debug:
            val_metrics = validate(
                model, val_loader, device, config,
                max_batches=2 if args.debug else max_val_batches)
            log.info("Val metrics: %s", val_metrics)
            if wandb_on:
                import wandb
                wandb.log(
                    {f"val/{k}": v for k, v in val_metrics.items()},
                    step=global_step,
                )
            if val_metrics.get("rmse", float("inf")) < best_val:
                best_val = val_metrics["rmse"]
                save_checkpoint(
                    model, optimizer, scheduler, epoch,
                    config, val_metrics, best_val, tag="best")

            run_name = lc.get("run_name", "run")
            log_sample_images(model, val_loader, device, variable,
                              epoch, wandb_on, run_name)

        # ── Periodic checkpoint ──────────────────────────────────────────
        save_every = tc.get("save_every_n_epochs", 10)
        if (epoch + 1) % save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch,
                config, val_metrics, best_val, tag=f"epoch_{epoch:03d}")

        if args.debug:
            log.info("Debug mode — stopping after 1 epoch.")
            break

    log.info("Training complete.  Best val RMSE = %.5f", best_val)
    if wandb_on:
        import wandb
        wandb.finish()


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a downscaling model")
    p.add_argument("--config", type=str, required=True, help="Path to YAML config")
    p.add_argument("--variable", type=str, default=None)
    p.add_argument("--scale", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None, dest="batch_size")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--resume", type=str, default=None, help="Checkpoint .pt path")
    p.add_argument("--no-wandb", action="store_true", dest="no_wandb")
    p.add_argument("--debug", action="store_true",
                   help="Run 2 train steps + 1 val step then exit (bs=2)")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    train(args)
