#!/usr/bin/env python
"""
Evaluate all downscaling models on 100 representative samples from each test set.

Output layout under eval_results/representative_eval/:
  reference/{test_set}/
    indices.npy                          # (100,) zarr indices
    targets/{variable}.npy               # (100, 512, 512) physical units
    bicubic/{variable}/{scale}x.npy      # (100, 512, 512) physical
    inputs/{variable}/{scale}x.npy       # (100, H//scale, W//scale) physical

  predictions/{test_set}/{model}/{variable}/{scale}x.npy
    unet / cgan           → (100, 512, 512) physical
    diffusion / unet_diff → (5, 100, 512, 512) physical   (5 ensemble members)

Usage (one process per variable, dispatched by SLURM):
    python scripts/evaluate_representative.py --variable precip
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader, Subset

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from scripts.dataset import AORCDataset
from scripts.models import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

VARIABLES  = ["precip", "humidity", "temp"]
SCALES     = [2, 4, 8, 16, 32]
TEST_SETS  = ["test_ood", "test_spatial", "test_temporal"]
# Evaluation order: run cheaper models first so diffusion-ensemble jobs
# can checkpoint-resume if the job times out mid-run.
MODEL_TYPES = ["unet", "cgan", "diffusion", "unet_diffusion"]
N_REP      = 100   # representative samples per test set
N_ENS      = 5     # diffusion ensemble members
BATCH_SIZE = 4     # inference batch size (lower if OOM)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variable",       required=True, choices=VARIABLES)
    p.add_argument("--processed_dir",  default=str(PROJECT_DIR / "processed"))
    p.add_argument("--checkpoint_dir", default=str(PROJECT_DIR / "checkpoints"))
    p.add_argument("--output_dir",     default=str(PROJECT_DIR / "eval_results/representative_eval"))
    p.add_argument("--n_rep",          type=int, default=N_REP)
    p.add_argument("--n_ensemble",     type=int, default=N_ENS)
    p.add_argument("--batch_size",     type=int, default=BATCH_SIZE)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Representative-sample selection
# ─────────────────────────────────────────────────────────────────────────────

def select_indices(processed_dir: Path, test_set: str, n: int = 100, seed: int = 42) -> np.ndarray:
    """
    Stratified sampling by per-sample mean precipitation intensity.
    Divides the full distribution into 10 equal-count bins and draws
    n // 10 samples from each bin, giving coverage of the full range
    (dry → extreme events).  Returns sorted indices.
    """
    zarr_path = processed_dir / test_set / "precip.zarr"
    data = zarr.open(str(zarr_path), mode="r")
    N = len(data)
    log.info("  computing per-sample means (%d samples) …", N)

    chunk = 512
    means = np.empty(N, dtype=np.float32)
    for i in range(0, N, chunk):
        end = min(i + chunk, N)
        means[i:end] = np.asarray(data[i:end]).mean(axis=(1, 2))

    n_bins   = 10
    n_per_bin = n // n_bins
    sorted_idx = np.argsort(means)          # ascending intensity

    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    bin_size = N // n_bins
    for b in range(n_bins):
        lo = b * bin_size
        hi = (b + 1) * bin_size if b < n_bins - 1 else N
        candidates = sorted_idx[lo:hi]
        chosen = rng.choice(candidates, size=n_per_bin, replace=False)
        selected.append(chosen)

    indices = np.sort(np.concatenate(selected)).astype(np.int64)
    return indices


# ─────────────────────────────────────────────────────────────────────────────
# Denormalization
# ─────────────────────────────────────────────────────────────────────────────

def denorm(y_norm: np.ndarray, variable: str, stats: dict) -> np.ndarray:
    s = stats[variable]
    y = (y_norm * s["std"] + s["mean"]).astype(np.float64)
    if variable == "precip":
        y = np.expm1(y)          # reverse log1p
    return y.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint loading
# ─────────────────────────────────────────────────────────────────────────────

def ckpt_path(ckpt_dir: Path, model_type: str, variable: str, scale: int) -> Path:
    """Return the checkpoint path for a given (model, variable, scale) triple."""
    if model_type == "unet":
        # The unet_precip 8x/16x/32x were re-trained as _v2; try that first.
        v2 = ckpt_dir / f"unet_{variable}_{scale}x_v2" / "best.pt"
        if v2.exists():
            return v2
        return ckpt_dir / f"unet_{variable}_{scale}x_full" / "best.pt"
    if model_type == "cgan":
        return ckpt_dir / f"cgan_{variable}_{scale}x_tacc" / "best.pt"
    if model_type == "diffusion":
        return ckpt_dir / f"diffusion_{variable}_{scale}x_tacc" / "best.pt"
    raise ValueError(f"Unknown model_type: {model_type!r}")


def load_model(path: Path, device: torch.device):
    log.info("    loading %s", path)
    ckpt  = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"]).to(device)
    sd    = ckpt["model_state_dict"]
    if isinstance(sd, dict) and "generator" in sd:
        # cGAN stores separate generator / discriminator dicts
        model.generator.load_state_dict(sd["generator"])
        model.discriminator.load_state_dict(sd["discriminator"])
    else:
        model.load_state_dict(sd)
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────────────────────────────────────

def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


@torch.no_grad()
def infer_unet_cgan(model, loader, variable: str, stats: dict, device: torch.device) -> np.ndarray:
    """Returns (100, 512, 512) in physical units."""
    parts: list[np.ndarray] = []
    for raw in loader:
        batch = to_device(raw[variable], device)
        pred  = model.get_prediction(batch)        # (B, 1, H, W) normalised
        arr   = pred.squeeze(1).cpu().float().numpy()
        parts.append(denorm(arr, variable, stats))
    return np.concatenate(parts, axis=0)           # (100, H, W)


@torch.no_grad()
def infer_diffusion(
    diff_model,
    loader,
    variable: str,
    stats: dict,
    device: torch.device,
    n_ensemble: int,
    unet_model=None,   # if set, replace y_hat with U-Net output first
) -> np.ndarray:
    """Returns (n_ensemble, 100, 512, 512) in physical units."""
    parts: list[np.ndarray] = []
    for raw in loader:
        batch = to_device(raw[variable], device)

        if unet_model is not None:
            # U-Net + Diffusion: swap y_hat for U-Net prediction
            y_unet = unet_model.get_prediction(batch)  # (B, 1, H, W) normalised
            batch  = dict(batch)
            batch["y_hat"] = y_unet

        # (n_ensemble, B, 1, H, W) normalised, separate members
        ens = diff_model.get_prediction(batch, n_samples=n_ensemble, return_separate=True)
        ens_np = ens.squeeze(2).cpu().float().numpy()           # (K, B, H, W)
        ens_phys = np.stack(
            [denorm(ens_np[k], variable, stats) for k in range(n_ensemble)]
        )                                                        # (K, B, H, W)
        parts.append(ens_phys)

    # concatenate along the batch dimension (axis=1)
    return np.concatenate(parts, axis=1)                        # (K, 100, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    variable      = args.variable
    processed_dir = Path(args.processed_dir)
    ckpt_dir      = Path(args.checkpoint_dir)
    out_dir       = Path(args.output_dir)
    device        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log.info("variable=%s  device=%s", variable, device)

    with open(processed_dir / "stats.json") as f:
        stats = json.load(f)

    # ── 1. Determine (or load) representative indices ──────────────────────
    ref_base = out_dir / "reference"
    all_indices: dict[str, np.ndarray] = {}

    for test_set in TEST_SETS:
        idx_path = ref_base / test_set / "indices.npy"
        if idx_path.exists():
            indices = np.load(idx_path)
            log.info("[%s] loaded existing indices (%d)", test_set, len(indices))
        else:
            log.info("[%s] selecting %d representative samples …", test_set, args.n_rep)
            indices = select_indices(processed_dir, test_set, n=args.n_rep)
            idx_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(idx_path, indices)
            log.info("[%s] saved indices → %s", test_set, idx_path)
        all_indices[test_set] = indices

    # ── 2. Save scale-independent reference targets (once per variable) ────
    for test_set in TEST_SETS:
        indices   = all_indices[test_set]
        tgt_path  = ref_base / test_set / "targets" / f"{variable}.npy"
        if not tgt_path.exists():
            tgt_path.parent.mkdir(parents=True, exist_ok=True)
            zdata   = zarr.open(str(processed_dir / test_set / f"{variable}.zarr"), mode="r")
            raw_sel = np.stack([np.asarray(zdata[int(i)]) for i in indices])  # (100, H, W)
            np.save(tgt_path, denorm(raw_sel, variable, stats))
            log.info("[%s] targets saved → %s", test_set, tgt_path)

    # ── 3. Save scale-dependent reference data (bicubic, LR input) ─────────
    for test_set in TEST_SETS:
        indices = all_indices[test_set]
        for scale in SCALES:
            bic_path = ref_base / test_set / "bicubic" / variable / f"{scale}x.npy"
            inp_path = ref_base / test_set / "inputs"  / variable / f"{scale}x.npy"
            if bic_path.exists() and inp_path.exists():
                continue
            bic_path.parent.mkdir(parents=True, exist_ok=True)
            inp_path.parent.mkdir(parents=True, exist_ok=True)

            ds  = AORCDataset(processed_dir, test_set, [variable], scale, augment=False)
            bics, inps = [], []
            for idx in indices:
                sample   = ds[int(idx)]
                var_data = sample[variable]
                bics.append(denorm(var_data["y_hat"].squeeze(0).numpy(), variable, stats))
                inps.append(denorm(var_data["x"].squeeze(0).numpy(),     variable, stats))

            np.save(bic_path, np.stack(bics))
            np.save(inp_path, np.stack(inps))
            log.info("[%s] bicubic+inputs saved  scale=%dx  var=%s", test_set, scale, variable)

    # ── 4. Model inference ─────────────────────────────────────────────────
    for scale in SCALES:
        log.info("━━━ scale=%dx ━━━", scale)

        # Build checkpoint paths
        unet_ckpt = ckpt_path(ckpt_dir, "unet",     variable, scale)
        diff_ckpt = ckpt_path(ckpt_dir, "diffusion", variable, scale)
        cgan_ckpt = ckpt_path(ckpt_dir, "cgan",      variable, scale)

        for model_type in MODEL_TYPES:
            log.info("  model=%s", model_type)

            # Check if all outputs already exist (resume support)
            all_done = all(
                (out_dir / "predictions" / ts / model_type / variable / f"{scale}x.npy").exists()
                for ts in TEST_SETS
            )
            if all_done:
                log.info("    all test-set outputs exist, skipping")
                continue

            # Load the required checkpoint(s)
            try:
                if model_type == "unet":
                    model_a = load_model(unet_ckpt, device)
                    model_b = None
                elif model_type == "cgan":
                    model_a = load_model(cgan_ckpt, device)
                    model_b = None
                elif model_type == "diffusion":
                    model_a = load_model(diff_ckpt, device)
                    model_b = None
                else:  # unet_diffusion
                    model_b = load_model(unet_ckpt, device)   # U-Net acts as conditioner
                    model_a = load_model(diff_ckpt, device)   # Diffusion is the main model
            except FileNotFoundError as exc:
                log.warning("    missing checkpoint — skipping: %s", exc)
                continue

            for test_set in TEST_SETS:
                out_path = out_dir / "predictions" / test_set / model_type / variable / f"{scale}x.npy"
                if out_path.exists():
                    log.info("    [%s] output exists, skipping", test_set)
                    continue
                out_path.parent.mkdir(parents=True, exist_ok=True)

                indices = all_indices[test_set]
                ds      = AORCDataset(processed_dir, test_set, [variable], scale, augment=False)
                subset  = Subset(ds, indices.tolist())
                loader  = DataLoader(
                    subset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=4,
                    pin_memory=True,
                )

                log.info("    [%s] running inference …", test_set)
                if model_type in ("unet", "cgan"):
                    preds = infer_unet_cgan(model_a, loader, variable, stats, device)
                    # shape: (100, 512, 512)
                elif model_type == "diffusion":
                    preds = infer_diffusion(model_a, loader, variable, stats, device,
                                            n_ensemble=args.n_ensemble)
                    # shape: (5, 100, 512, 512)
                else:  # unet_diffusion
                    preds = infer_diffusion(model_a, loader, variable, stats, device,
                                            n_ensemble=args.n_ensemble, unet_model=model_b)
                    # shape: (5, 100, 512, 512)

                np.save(out_path, preds)
                log.info("    [%s] saved %s → %s", test_set, preds.shape, out_path)

            # Free GPU memory before loading next model
            del model_a, model_b
            gc.collect()
            torch.cuda.empty_cache()

    log.info("Done — variable=%s", variable)


if __name__ == "__main__":
    main()
