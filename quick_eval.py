#!/usr/bin/env python
"""Quick side-by-side evaluation: trained model vs bicubic baseline.

Usage:
    python scripts/quick_eval.py \
        --checkpoint checkpoints/unet_precip_8x_sanity/best.pt \
        --variable precip --scale 8 --n-samples 100
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.dataset import AORCDataset
from scripts.models import build_model

log = logging.getLogger("quick_eval")

CONFIG = {
    "processed_dir": "processed/",
    "output_dir":    "eval_results/quick_eval/",
    "split":         "test_ood",
}


# ── helpers ────────────────────────────────────────────────────────────────

def load_unet_from_checkpoint(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg).to(device)
    sd = ckpt["model_state_dict"]
    if hasattr(model, "opt_G"):
        model.generator.load_state_dict(sd["generator"])
        model.discriminator.load_state_dict(sd["discriminator"])
    else:
        model.load_state_dict(sd)
    model.eval()
    return model, cfg


def kl_divergence(y, yh, n_bins=50):
    lo, hi = min(y.min(), yh.min()), max(y.max(), yh.max())
    if hi <= lo:
        hi = lo + 1.0
    bins = np.linspace(lo, hi, n_bins + 1)
    p, _ = np.histogram(y, bins=bins, density=True)
    q, _ = np.histogram(yh, bins=bins, density=True)
    p = p + 1e-10; q = q + 1e-10
    p /= p.sum(); q /= q.sum()
    return float(max(0.0, np.sum(p * np.log(p / q))))


def compute_metrics(y_true_np, y_pred_np, valid):
    y = y_true_np[valid]; yh = y_pred_np[valid]
    return {
        "rmse":   float(np.sqrt(np.mean((yh - y) ** 2))),
        "mae":    float(np.mean(np.abs(yh - y))),
        "kl_div": kl_divergence(y, yh),
    }


def _flatten(raw_batch, variable, device):
    inner = raw_batch[variable]
    return {k: v.to(device, non_blocking=True)
            for k, v in inner.items() if isinstance(v, torch.Tensor)}


# ── main ───────────────────────────────────────────────────────────────────

def run_quick_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    model, cfg = load_unet_from_checkpoint(args.checkpoint, device)
    variable = args.variable
    scale = args.scale

    ds = AORCDataset(
        CONFIG["processed_dir"], CONFIG["split"], [variable], scale,
        mode="residual", augment=False, max_samples=args.n_samples,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
    log.info("Evaluating %d samples from %s (var=%s, scale=%d)",
             len(ds), CONFIG["split"], variable, scale)

    unet_metrics, bicubic_metrics = [], []

    for raw_batch in tqdm(loader, desc="Evaluating"):
        batch = _flatten(raw_batch, variable, device)
        y_true = batch["y"][0, 0].cpu().numpy()
        y_hat  = batch["y_hat"][0, 0].cpu().numpy()
        valid  = ~np.isnan(y_true)
        if valid.sum() < 100:
            continue

        with torch.no_grad():
            y_pred = model.get_prediction(batch)[0, 0].cpu().numpy()

        unet_metrics.append(compute_metrics(y_true, y_pred, valid))
        bicubic_metrics.append(compute_metrics(y_true, y_hat, valid))

    def _agg(mlist):
        keys = mlist[0].keys()
        return {k: (np.mean([m[k] for m in mlist]),
                     np.std([m[k] for m in mlist])) for k in keys}

    ua = _agg(unet_metrics)
    ba = _agg(bicubic_metrics)

    print(f"\n{'Metric':<12} {'Bicubic mean':>14} {'U-Net mean':>12} "
          f"{'Delta (%)':>10}")
    print("-" * 52)
    for k in ["rmse", "mae", "kl_div"]:
        bm, um = ba[k][0], ua[k][0]
        dp = (um - bm) / (abs(bm) + 1e-10) * 100
        arrow = "v" if dp < 0 else "^"
        print(f"{k:<12} {bm:>14.5f} {um:>12.5f} {dp:>+8.1f}% {arrow}")

    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, agg in [("bicubic", ba), ("unet", ua)]:
        for metric, (mean, std) in agg.items():
            rows.append({"model": name, "metric": metric,
                         "mean": mean, "std": std,
                         "variable": variable, "scale": scale})
    csv_path = out_dir / f"quick_eval_{variable}_{scale}x.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    log.info("Saved metrics -> %s", csv_path)

    # ── Visual comparison: 5 evenly-spaced samples ─────────────────────
    sample_indices = np.linspace(0, len(ds) - 1, 5, dtype=int)
    fig, axes = plt.subplots(5, 3, figsize=(15, 25))
    fig.suptitle(
        f"Quick eval: {variable} {scale}\u00d7 \u2014 OOD split\n"
        "Left: Bicubic  |  Middle: U-Net  |  Right: Ground truth",
        fontsize=13,
    )
    for row, sidx in enumerate(sample_indices):
        raw = ds[sidx]
        b = {k: v.unsqueeze(0).to(device)
             for k, v in raw[variable].items()
             if isinstance(v, torch.Tensor)}
        yt = b["y"][0, 0].cpu().numpy()
        yh = b["y_hat"][0, 0].cpu().numpy()
        with torch.no_grad():
            yp = model.get_prediction(b)[0, 0].cpu().numpy()
        vmin, vmax = float(yt.min()), float(yt.max())
        for col, (field, title) in enumerate([
            (yh, "Bicubic"), (yp, "U-Net"), (yt, "True"),
        ]):
            ax = axes[row, col]
            im = ax.imshow(field, cmap="YlGnBu", vmin=vmin, vmax=vmax,
                           origin="upper")
            ax.set_title(f"Sample {sidx} \u2014 {title}", fontsize=10)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig_path = out_dir / f"quick_eval_{variable}_{scale}x_samples.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"\nSample figure saved -> {fig_path}")
    plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description="Quick model-vs-bicubic eval")
    p.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    p.add_argument("--variable", default="precip")
    p.add_argument("--scale", type=int, default=8)
    p.add_argument("--n-samples", type=int, default=100, dest="n_samples")
    run_quick_eval(p.parse_args())
