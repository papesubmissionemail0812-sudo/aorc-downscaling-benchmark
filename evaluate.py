#!/usr/bin/env python
"""Comprehensive evaluation script for meteorological super-resolution.

First use case: bicubic baseline across all scales, variables, and test splits.
Designed so any trained model can be plugged in via --model-checkpoint.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --variable precip --scale 4 --split test_ood
    python scripts/evaluate.py --no-plots
    python scripts/evaluate.py --model-checkpoint checkpoints/unet_precip_4x/best.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.stats import wasserstein_distance
from skimage.metrics import structural_similarity as ssim_fn
from tabulate import tabulate
import torch
from pytorch_msssim import ms_ssim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.dataset import AORCDataset

log = logging.getLogger("evaluate")

CONFIG = {
    "processed_dir": "processed/",
    "stats_path":    "processed/stats.json",
    "output_dir":    "eval_results/",
    "scales":        [2, 4, 8, 16, 32],
    "variables":     ["precip", "humidity", "temp"],
    "splits":        ["test_temporal", "test_spatial", "test_ood"],
    "n_samples":     200,
    "batch_size":    1,
    "num_workers":   4,
    "device":        "cpu",
}

COLORS = {
    "test_temporal": "#0077BB",
    "test_spatial":  "#EE7733",
    "test_ood":      "#CC3311",
}
SPLIT_LABELS = {
    "test_temporal": "Temporal",
    "test_spatial":  "Spatial",
    "test_ood":      "OOD",
}
SCALE_LABELS = ["2x", "4x", "8x", "16x", "32x"]
VAR_UNITS = {"precip": "kg/m$^2$", "humidity": "kg/kg", "temp": "K"}
VAR_NICE  = {"precip": "Precipitation", "humidity": "Humidity", "temp": "Temperature"}
FIELD_SIZE = 512
VARIOGRAM_LAGS = [1, 2, 4, 8, 16, 32, 64]
FSS_THRESHOLDS = [0.1, 1.0, 5.0]
FSS_NEIGHBORHOODS = [1, 3, 7, 15, 31]

SANE_RANGES = {
    "temp":     (250, 320),
    "humidity": (0, 0.03),
    "precip":   (0, 50),
}

# ═════════════════════════════════════════════════════════════════════════════
# Evaluator protocols
# ═════════════════════════════════════════════════════════════════════════════


class BicubicEvaluator:
    """Baseline: prediction is the bicubic upsample already in the batch."""

    def get_prediction(self, batch: dict) -> np.ndarray:
        return batch["y_hat"].squeeze().numpy()


class ModelEvaluator:
    """Plug-in for trained models. Load from checkpoint, run on device."""

    def __init__(self, model, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.device = torch.device(device)

    @staticmethod
    def from_checkpoint(path: str, device: str = "cpu"):
        from scripts.models import build_model
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = build_model(ckpt["config"])
        if hasattr(model, "opt_G"):
            model.generator.load_state_dict(ckpt["model_state_dict"]["generator"])
            model.discriminator.load_state_dict(ckpt["model_state_dict"]["discriminator"])
        else:
            model.load_state_dict(ckpt["model_state_dict"])
        return ModelEvaluator(model, device)

    def get_prediction(self, batch: dict) -> np.ndarray:
        with torch.no_grad():
            b = {k: v.to(self.device) for k, v in batch.items()
                 if hasattr(v, "to")}
            y_pred = self.model.get_prediction(b)
        return y_pred.squeeze().cpu().numpy()


# ═════════════════════════════════════════════════════════════════════════════
# Metrics computer
# ═════════════════════════════════════════════════════════════════════════════


class MetricsComputer:
    def __init__(self, stats: dict, variable: str):
        self.variable = variable
        self.mean = stats[variable]["mean"]
        self.std  = stats[variable]["std"]

    def denormalize(self, x_norm: np.ndarray) -> np.ndarray:
        x = x_norm * self.std + self.mean
        if self.variable == "precip":
            x = np.expm1(x)
            x = np.clip(x, 0.0, None)
        return x.astype(np.float32)

    def sanity_check(self, x: np.ndarray, label: str) -> None:
        lo, hi = SANE_RANGES.get(self.variable, (-1e30, 1e30))
        vmin = np.nanmin(x)
        vmax = np.nanmax(x)
        if vmin < lo * 3 or vmax > hi * 3:
            log.warning("SANITY %s %s: range [%.4g, %.4g] outside 3x [%.4g, %.4g]",
                        self.variable, label, vmin, vmax, lo * 3, hi * 3)

    # ── Tier 1: pixel-wise ────────────────────────────────────────────────

    def tier1(self, y: np.ndarray, yh: np.ndarray,
              mask: np.ndarray) -> dict[str, float]:
        diff = yh[mask] - y[mask]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        mae  = float(np.mean(np.abs(diff)))
        bias = float(np.mean(diff))

        ymin, ymax = float(y[mask].min()), float(y[mask].max())
        drange = ymax - ymin if ymax > ymin else 1.0
        y01   = (y   - ymin) / drange
        yh01  = (yh  - ymin) / drange
        h, w = int(y01.shape[0]), int(y01.shape[1])
        # MS-SSIM (5 scales) needs min side > 160 in pytorch_msssim; else SSIM.
        if min(h, w) >= 160:
            y_t = torch.from_numpy(y01).to(dtype=torch.float32).view(1, 1, h, w)
            yh_t = torch.from_numpy(yh01).to(dtype=torch.float32).view(1, 1, h, w)
            with torch.no_grad():
                ms_ssim_val = float(ms_ssim(y_t, yh_t, data_range=1.0).item())
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ms_ssim_val = float(
                    ssim_fn(y01, yh01, win_size=3, data_range=1.0))

        return {"rmse": rmse, "mae": mae, "bias": bias, "ms_ssim": ms_ssim_val}

    # ── Tier 2: distributional ────────────────────────────────────────────

    def tier2(self, y: np.ndarray, yh: np.ndarray,
              mask: np.ndarray) -> dict[str, float]:
        yv  = y[mask].ravel()
        yhv = yh[mask].ravel()

        wd = float(wasserstein_distance(yv, yhv))

        nbins = 50
        eps = 1e-10
        lo, hi = float(yv.min()), float(yv.max())
        if hi <= lo:
            hi = lo + 1.0
        bins = np.linspace(lo, hi, nbins + 1)
        p, _ = np.histogram(yv, bins=bins, density=True)
        q, _ = np.histogram(yhv, bins=bins, density=True)
        p = p + eps;  q = q + eps
        p /= p.sum(); q /= q.sum()
        kl = float(np.sum(p * np.log(p / q)))

        qs = {}
        for qt in (0.90, 0.95, 0.99):
            thr = np.quantile(yv, qt)
            above = yv >= thr
            if above.sum() == 0:
                qs[f"q{int(qt*100)}"] = 0.0
            else:
                qs[f"q{int(qt*100)}"] = float(np.mean((yv[above] - yhv[above]) ** 2))

        if self.variable == "precip":
            wet = yv > 0.1
            if wet.sum() > 10:
                p99_true = np.percentile(yv[wet], 99)
                p99_pred = np.percentile(yhv[wet], 99)
            else:
                p99_true = p99_pred = 0.0
        else:
            p99_true = np.percentile(yv, 99)
            p99_pred = np.percentile(yhv, 99)
        raw = (p99_pred - p99_true) / (np.abs(p99_true) + 1e-3) * 100
        extreme_bias_pct = float(np.clip(raw, -200, 200))

        return {"wasserstein": wd, "kl": kl, **qs,
                "extreme_bias_pct": extreme_bias_pct}

    # ── Tier 3: spatial structure ─────────────────────────────────────────

    @staticmethod
    def radial_psd(field: np.ndarray) -> np.ndarray:
        field = field - np.nanmean(field)
        field = np.nan_to_num(field, nan=0.0)
        f = np.fft.fft2(field)
        fshift = np.fft.fftshift(f)
        mag = np.abs(fshift) ** 2
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        y_idx, x_idx = np.ogrid[:h, :w]
        r = np.sqrt((x_idx - cx) ** 2 + (y_idx - cy) ** 2).astype(int)
        psd = np.bincount(r.ravel(), mag.ravel())
        cnt = np.bincount(r.ravel())
        return psd / (cnt + 1e-10)

    def tier3_psd(self, y: np.ndarray, yh: np.ndarray,
                  mask: np.ndarray) -> dict:
        y_fill  = np.where(mask, y, np.nanmean(y))
        yh_fill = np.where(mask, yh, np.nanmean(yh))
        psd_t = self.radial_psd(y_fill)
        psd_p = self.radial_psd(yh_fill)
        n = min(len(psd_t), len(psd_p))
        psd_t, psd_p = psd_t[:n], psd_p[:n]
        ratio = float(np.mean(psd_p[1:]) / (np.mean(psd_t[1:]) + 1e-10))
        return {"psd_true": psd_t, "psd_pred": psd_p, "psd_ratio": ratio}

    @staticmethod
    def variogram(field: np.ndarray, lag: int) -> float:
        diff_h = field[:, lag:] - field[:, :-lag]
        diff_v = field[lag:, :] - field[:-lag, :]
        vals = np.concatenate([diff_h.ravel(), diff_v.ravel()])
        return float(0.5 * np.mean(vals ** 2))

    def tier3_variogram(self, y: np.ndarray, yh: np.ndarray,
                        mask: np.ndarray) -> dict:
        y_fill  = np.where(mask, y,  np.nanmean(y))
        yh_fill = np.where(mask, yh, np.nanmean(yh))
        vt = [self.variogram(y_fill, lag) for lag in VARIOGRAM_LAGS]
        vp = [self.variogram(yh_fill, lag) for lag in VARIOGRAM_LAGS]
        return {"vario_true": np.array(vt), "vario_pred": np.array(vp),
                "lags": np.array(VARIOGRAM_LAGS)}

    def tier3_corr_length(self, y: np.ndarray, yh: np.ndarray,
                          mask: np.ndarray) -> float:
        error = np.where(mask, yh - y, 0.0)
        error = error - error.mean()
        h = error.shape[0]
        row = error[h // 2, :]
        acf = np.correlate(row, row, mode="full")
        if acf.max() > 0:
            acf = acf / acf.max()
        center = acf[len(acf) // 2:]
        idx = np.argmax(center < 1.0 / np.e)
        return float(idx + 1) if idx > 0 else float(len(center))

    # ── Precipitation-specific ────────────────────────────────────────────

    def precip_fss(self, y: np.ndarray, yh: np.ndarray,
                   threshold: float, neighborhood: int) -> float:
        obs  = uniform_filter((y >= threshold).astype(float), size=neighborhood)
        pred = uniform_filter((yh >= threshold).astype(float), size=neighborhood)
        num  = np.mean((pred - obs) ** 2)
        den  = np.mean(pred ** 2) + np.mean(obs ** 2)
        return 1.0 - num / den if den > 0 else 1.0

    def precip_metrics(self, y: np.ndarray, yh: np.ndarray,
                       mask: np.ndarray) -> dict:
        yv  = y[mask]
        yhv = yh[mask]

        wet_true = float(np.mean(yv > 0.1))
        wet_pred = float(np.mean(yhv > 0.1))
        wet_err  = wet_pred - wet_true

        thr = 1.0
        hits   = float(np.sum((yhv >= thr) & (yv >= thr)))
        misses = float(np.sum((yhv < thr)  & (yv >= thr)))
        fa     = float(np.sum((yhv >= thr) & (yv < thr)))
        hit_rate = hits / (hits + misses + 1e-10)
        far      = fa / (fa + hits + 1e-10)

        fss_matrix = np.zeros((len(FSS_THRESHOLDS), len(FSS_NEIGHBORHOODS)))
        y_fill  = np.where(mask, y, 0.0)
        yh_fill = np.where(mask, yh, 0.0)
        for i, thr_f in enumerate(FSS_THRESHOLDS):
            for j, nbr in enumerate(FSS_NEIGHBORHOODS):
                fss_matrix[i, j] = self.precip_fss(y_fill, yh_fill, thr_f, nbr)

        return {"wet_area_error": wet_err, "hit_rate": hit_rate, "far": far,
                "fss_matrix": fss_matrix}


# ═════════════════════════════════════════════════════════════════════════════
# Evaluation loop
# ═════════════════════════════════════════════════════════════════════════════


def evaluate_split(
    evaluator, split: str, variable: str, scale: int, config: dict
) -> dict:
    """Evaluate one (split, variable, scale) combination.

    Returns a dict with all aggregated metrics plus PSD/variogram curves.
    """
    ds = AORCDataset(
        config["processed_dir"], split, [variable], scale,
        mode="full", augment=False,
    )

    n_total = len(ds)
    n_use = config.get("n_samples") or n_total
    n_use = min(n_use, n_total)

    rng = np.random.RandomState(42)
    indices = rng.choice(n_total, size=n_use, replace=False) if n_use < n_total else np.arange(n_total)
    subset = Subset(ds, indices)

    loader = DataLoader(
        subset,
        batch_size=config.get("batch_size", 1),
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        pin_memory=False,
    )

    with open(config["stats_path"]) as f:
        stats = json.load(f)
    mc = MetricsComputer(stats, variable)

    tier1_acc = []
    tier2_acc = []
    corr_lengths = []
    psd_true_acc = None
    psd_pred_acc = None
    vario_true_acc = None
    vario_pred_acc = None
    n_psd = 0
    precip_acc = [] if variable == "precip" else None
    fss_acc = None

    reservoir_y = []
    reservoir_yh = []
    reservoir_max = 50_000

    for batch_raw in tqdm(loader, desc=f"  {split}/{variable}/{scale}x",
                          leave=False, unit="batch"):
        batch = batch_raw[variable]
        y_norm  = batch["y"].squeeze().numpy()
        yh_norm = evaluator.get_prediction(batch)

        y  = mc.denormalize(y_norm)
        yh = mc.denormalize(yh_norm)
        mc.sanity_check(y, "y")
        mc.sanity_check(yh, "y_hat")

        valid = ~np.isnan(y)
        if valid.sum() < 100:
            continue

        tier1_acc.append(mc.tier1(y, yh, valid))
        tier2_acc.append(mc.tier2(y, yh, valid))

        psd_res = mc.tier3_psd(y, yh, valid)
        if psd_true_acc is None:
            psd_true_acc = np.zeros_like(psd_res["psd_true"])
            psd_pred_acc = np.zeros_like(psd_res["psd_pred"])
        n = min(len(psd_true_acc), len(psd_res["psd_true"]))
        psd_true_acc[:n] += psd_res["psd_true"][:n]
        psd_pred_acc[:n] += psd_res["psd_pred"][:n]
        n_psd += 1

        vr = mc.tier3_variogram(y, yh, valid)
        if vario_true_acc is None:
            vario_true_acc = np.zeros_like(vr["vario_true"])
            vario_pred_acc = np.zeros_like(vr["vario_pred"])
        vario_true_acc += vr["vario_true"]
        vario_pred_acc += vr["vario_pred"]

        corr_lengths.append(mc.tier3_corr_length(y, yh, valid))

        if variable == "precip":
            pm = mc.precip_metrics(y, yh, valid)
            precip_acc.append({k: v for k, v in pm.items() if k != "fss_matrix"})
            if fss_acc is None:
                fss_acc = np.zeros_like(pm["fss_matrix"])
            fss_acc += pm["fss_matrix"]

        yv  = y[valid].ravel()
        yhv = yh[valid].ravel()
        n_pick = min(1000, len(yv))
        idx = rng.choice(len(yv), size=n_pick, replace=False)
        reservoir_y.extend(yv[idx].tolist())
        reservoir_yh.extend(yhv[idx].tolist())
        if len(reservoir_y) > reservoir_max:
            keep = rng.choice(len(reservoir_y), reservoir_max, replace=False)
            reservoir_y  = [reservoir_y[i] for i in keep]
            reservoir_yh = [reservoir_yh[i] for i in keep]

    if not tier1_acc:
        log.warning("No valid samples for %s/%s/%dx", split, variable, scale)
        return {}

    def _agg(lst, key):
        vals = [d[key] for d in lst if key in d]
        return float(np.mean(vals)), float(np.std(vals))

    result = {}
    for k in ("rmse", "mae", "bias", "ms_ssim"):
        m, s = _agg(tier1_acc, k)
        result[f"{k}_mean"] = m
        result[f"{k}_std"]  = s

    for k in ("wasserstein", "kl", "q90", "q95", "q99", "extreme_bias_pct"):
        m, s = _agg(tier2_acc, k)
        result[f"{k}_mean"] = m

    result["corr_length"] = float(np.mean(corr_lengths))

    if n_psd > 0:
        psd_true_avg = psd_true_acc / n_psd
        psd_pred_avg = psd_pred_acc / n_psd
        result["psd_ratio"] = float(
            np.mean(psd_pred_avg[1:]) / (np.mean(psd_true_avg[1:]) + 1e-10))
        result["_psd_true"] = psd_true_avg
        result["_psd_pred"] = psd_pred_avg

    if vario_true_acc is not None and n_psd > 0:
        result["_vario_true"] = vario_true_acc / n_psd
        result["_vario_pred"] = vario_pred_acc / n_psd

    if variable == "precip" and precip_acc:
        for k in ("wet_area_error", "hit_rate", "far"):
            m, _ = _agg(precip_acc, k)
            result[f"{k}_mean"] = m
        if fss_acc is not None:
            result["_fss_matrix"] = fss_acc / max(len(precip_acc), 1)

    result["_condvar"] = _conditional_variance(
        np.array(reservoir_y), np.array(reservoir_yh))
    result["_reservoir_true"] = np.array(reservoir_y, dtype=np.float32)
    result["_reservoir_pred"] = np.array(reservoir_yh, dtype=np.float32)

    result["variable"] = variable
    result["split"] = split
    result["scale"] = scale
    return result


def _conditional_variance(y_arr: np.ndarray, yh_arr: np.ndarray,
                          n_bins: int = 20) -> dict:
    """Bin y into quantile bins, compute conditional stats."""
    if len(y_arr) < n_bins * 10:
        return {"bin_centers": [], "std_y": [], "std_yh": [], "cond_bias": []}
    try:
        edges = np.quantile(y_arr, np.linspace(0, 1, n_bins + 1))
    except Exception:
        return {"bin_centers": [], "std_y": [], "std_yh": [], "cond_bias": []}

    edges = np.unique(edges)
    if len(edges) < 3:
        return {"bin_centers": [], "std_y": [], "std_yh": [], "cond_bias": []}

    bin_idx = np.digitize(y_arr, edges) - 1
    bin_idx = np.clip(bin_idx, 0, len(edges) - 2)

    centers, std_y, std_yh, cond_bias = [], [], [], []
    for b in range(len(edges) - 1):
        sel = bin_idx == b
        if sel.sum() < 5:
            continue
        centers.append(float(np.mean(y_arr[sel])))
        std_y.append(float(np.std(y_arr[sel])))
        std_yh.append(float(np.std(yh_arr[sel])))
        cond_bias.append(float(np.mean(yh_arr[sel] - y_arr[sel])))

    return {"bin_centers": centers, "std_y": std_y,
            "std_yh": std_yh, "cond_bias": cond_bias}


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

def _setup_style():
    plt.rcParams.update({
        "font.family":     "serif",
        "text.usetex":     False,
        "font.size":       12,
        "axes.labelsize":  14,
        "axes.titlesize":  16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
        "figure.titlesize": 16,
        "axes.grid":       True,
        "grid.alpha":      0.3,
        "grid.linewidth":  0.5,
    })
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        pass
    plt.rcParams.update({
        "font.family": "serif",
        "text.usetex": False,
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
    })


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("  saved %s", path)


def _scale_x(scales):
    return [np.log2(s) for s in scales]


def _scale_cmap(n_scales=5):
    cmap = plt.cm.viridis
    return [cmap(i / max(n_scales - 1, 1)) for i in range(n_scales)]


def plot_tier1(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 1: Tier-1 metrics vs scale, shaded error bands."""
    _setup_style()
    variables = sorted({r["variable"] for r in all_results})
    for var in variables:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle(f"Pixel-wise metrics \u2014 {VAR_NICE.get(var, var)} ({prefix})")
        metrics = [("rmse", f"RMSE ({VAR_UNITS.get(var, '')})"),
                   ("mae",  f"MAE ({VAR_UNITS.get(var, '')})"),
                   ("bias", f"Bias ({VAR_UNITS.get(var, '')})"),
                   ("ms_ssim", "MS-SSIM")]
        for ax, (key, label) in zip(axes.flat, metrics):
            for split in CONFIG["splits"]:
                rows = sorted(
                    [r for r in all_results
                     if r["variable"] == var and r["split"] == split],
                    key=lambda r: r["scale"])
                if not rows:
                    continue
                x = _scale_x([r["scale"] for r in rows])
                means = np.array([r.get(f"{key}_mean", 0) for r in rows])
                stds  = np.array([r.get(f"{key}_std", 0) for r in rows])
                c = COLORS.get(split, "grey")
                ax.plot(x, means, "-o", color=c, markersize=5,
                        label=SPLIT_LABELS.get(split, split))
                ax.fill_between(x, means - stds, means + stds,
                                color=c, alpha=0.15)
            ax.set_xticks(_scale_x(CONFIG["scales"]))
            ax.set_xticklabels(SCALE_LABELS)
            ax.set_ylabel(label)
            ax.set_xlabel("Downscaling factor")
            ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        _save(fig, fig_dir / f"{prefix}_{var}_tier1.png")


def plot_tier2(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 2: Distributional metrics vs scale."""
    _setup_style()
    variables = sorted({r["variable"] for r in all_results})
    for var in variables:
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        fig.suptitle(
            f"Distributional metrics \u2014 {VAR_NICE.get(var, var)} ({prefix})")
        metrics = [("wasserstein", f"Wasserstein ({VAR_UNITS.get(var, '')})"),
                   ("kl", "KL divergence"),
                   ("q95", f"Q95 score ({VAR_UNITS.get(var, '')}$^2$)"),
                   ("extreme_bias_pct", "Extreme bias (%)")]
        for ax, (key, label) in zip(axes.flat, metrics):
            for split in CONFIG["splits"]:
                rows = sorted(
                    [r for r in all_results
                     if r["variable"] == var and r["split"] == split],
                    key=lambda r: r["scale"])
                if not rows:
                    continue
                x = _scale_x([r["scale"] for r in rows])
                means = [r.get(f"{key}_mean", 0) for r in rows]
                c = COLORS.get(split, "grey")
                ax.plot(x, means, "-o", color=c, markersize=5,
                        label=SPLIT_LABELS.get(split, split))
            ax.set_xticks(_scale_x(CONFIG["scales"]))
            ax.set_xticklabels(SCALE_LABELS)
            ax.set_ylabel(label)
            ax.set_xlabel("Downscaling factor")
            ax.legend()
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        _save(fig, fig_dir / f"{prefix}_{var}_tier2.png")


def plot_psd(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 3: Consolidated PSD per variable (1 row x 3 cols = splits)."""
    _setup_style()
    scales_sorted = sorted(CONFIG["scales"])
    scmap = _scale_cmap(len(scales_sorted))
    splits_present = [s for s in CONFIG["splits"]
                      if any(r["split"] == s for r in all_results)]

    for var in sorted({r["variable"] for r in all_results}):
        fig, axes = plt.subplots(1, len(splits_present), figsize=(18, 6),
                                 squeeze=False, sharey=True)
        fig.suptitle(
            f"Power spectral density \u2014 {VAR_NICE.get(var, var)} ({prefix})")
        for col, split in enumerate(splits_present):
            ax = axes[0, col]
            for si, sc in enumerate(scales_sorted):
                r = next((r for r in all_results
                          if r["variable"] == var and r["split"] == split
                          and r["scale"] == sc and "_psd_true" in r), None)
                if r is None:
                    continue
                k = np.arange(1, len(r["_psd_true"]))
                pt = r["_psd_true"][1:]
                pp = r["_psd_pred"][1:]
                c = scmap[si]
                ax.loglog(k, pt, "-", color=c, alpha=0.45, linewidth=1)
                ax.loglog(k, pp, "--", color=c, linewidth=1.5,
                          label=f"{sc}x pred")
                k_nyq = FIELD_SIZE / (2 * sc)
                ax.axvline(k_nyq, color=c, linestyle=":", linewidth=0.8,
                           alpha=0.5)
            ax.loglog([], [], "-", color="grey", alpha=0.5, label="True (solid)")
            ax.loglog([], [], "--", color="grey", label="Pred (dashed)")
            ax.set_title(SPLIT_LABELS.get(split, split))
            ax.set_xlabel("Wavenumber $k$ (1/pixels)")
            if col == 0:
                ax.set_ylabel("Power")
            ax.legend(fontsize=9, loc="lower left")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        _save(fig, fig_dir / f"{prefix}_{var}_psd.png")


def plot_variogram(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 4: Consolidated variogram per variable (1 x 3 cols = splits)."""
    _setup_style()
    scales_sorted = sorted(CONFIG["scales"])
    scmap = _scale_cmap(len(scales_sorted))
    splits_present = [s for s in CONFIG["splits"]
                      if any(r["split"] == s for r in all_results)]

    for var in sorted({r["variable"] for r in all_results}):
        fig, axes = plt.subplots(1, len(splits_present), figsize=(12, 5),
                                 squeeze=False, sharey=True)
        fig.suptitle(
            f"Variogram \u2014 {VAR_NICE.get(var, var)} ({prefix})")
        for col, split in enumerate(splits_present):
            ax = axes[0, col]
            for si, sc in enumerate(scales_sorted):
                r = next((r for r in all_results
                          if r["variable"] == var and r["split"] == split
                          and r["scale"] == sc and "_vario_true" in r), None)
                if r is None:
                    continue
                c = scmap[si]
                ax.plot(VARIOGRAM_LAGS, r["_vario_true"], "-o", color=c,
                        markersize=4, label=f"{sc}x true")
                ax.plot(VARIOGRAM_LAGS, r["_vario_pred"], "--s", color=c,
                        markersize=4, label=f"{sc}x pred")
            ax.set_xscale("log", base=2)
            ax.set_title(SPLIT_LABELS.get(split, split))
            ax.set_xlabel("Lag (pixels)")
            if col == 0:
                ax.set_ylabel(f"Variogram ({VAR_UNITS.get(var, '')}$^2$)")
            ax.legend(fontsize=8, ncol=2)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        _save(fig, fig_dir / f"{prefix}_{var}_variogram.png")


def plot_fss(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 5 (precip only): FSS heatmap."""
    _setup_style()
    for split in CONFIG["splits"]:
        rows = sorted(
            [r for r in all_results
             if r["variable"] == "precip" and r["split"] == split
             and "_fss_matrix" in r],
            key=lambda r: r["scale"])
        if not rows:
            continue
        fig, axes = plt.subplots(1, len(rows),
                                 figsize=(4.2 * len(rows), 4), squeeze=False)
        fig.suptitle(
            f"Fractions Skill Score \u2014 Precip / "
            f"{SPLIT_LABELS.get(split, split)} ({prefix})")
        for ax, r in zip(axes[0], rows):
            m = r["_fss_matrix"]
            im = ax.imshow(m, cmap="RdYlGn", vmin=0, vmax=1,
                           aspect="auto", origin="lower")
            ax.set_xticks(range(len(FSS_NEIGHBORHOODS)))
            ax.set_xticklabels(FSS_NEIGHBORHOODS)
            ax.set_yticks(range(len(FSS_THRESHOLDS)))
            ax.set_yticklabels(FSS_THRESHOLDS)
            ax.set_xlabel("Neighborhood (px)")
            ax.set_ylabel("Threshold (kg/m$^2$)")
            ax.set_title(f"{r['scale']}x")
            for ii in range(m.shape[0]):
                for jj in range(m.shape[1]):
                    ax.text(jj, ii, f"{m[ii,jj]:.2f}", ha="center",
                            va="center", fontsize=10,
                            color="white" if m[ii, jj] < 0.5 else "black")
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        _save(fig, fig_dir / f"{prefix}_precip_{split}_fss.png")


def plot_condvar(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 6: Conditional variance."""
    _setup_style()
    for var in sorted({r["variable"] for r in all_results}):
        for split in CONFIG["splits"]:
            rows = sorted(
                [r for r in all_results
                 if r["variable"] == var and r["split"] == split
                 and "_condvar" in r],
                key=lambda r: r["scale"])
            if not rows:
                continue
            fig, axes = plt.subplots(1, len(rows),
                                     figsize=(4.2 * len(rows), 4.5),
                                     squeeze=False)
            fig.suptitle(
                f"Conditional variance \u2014 {VAR_NICE.get(var, var)} / "
                f"{SPLIT_LABELS.get(split, split)} ({prefix})")
            for ax, r in zip(axes[0], rows):
                cv = r["_condvar"]
                if not cv["bin_centers"]:
                    ax.set_title(f"{r['scale']}x (no data)")
                    continue
                bc = cv["bin_centers"]
                ax.plot(bc, cv["std_y"], "-o", color="#0077BB",
                        label="$\\sigma$(y)", markersize=3)
                ax.plot(bc, cv["std_yh"], "-s", color="#EE7733",
                        label="$\\sigma$($\\hat{y}$)", markersize=3)
                ax.set_xlabel(f"{VAR_NICE.get(var, var)} ({VAR_UNITS.get(var, '')})")
                ax.set_ylabel("Conditional std")
                ax.set_title(f"{r['scale']}x")
                ax.legend(fontsize=10, loc="upper left")
                ax2 = ax.twinx()
                ax2.plot(bc, cv["cond_bias"], "--", color="grey",
                         alpha=0.7, label="bias")
                ax2.set_ylabel("Cond. bias", color="grey")
                ax2.tick_params(axis="y", labelcolor="grey")
            fig.tight_layout(rect=[0, 0, 1, 0.91])
            _save(fig, fig_dir / f"{prefix}_{var}_{split}_condvar.png")


def plot_summary_heatmap(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 7: Summary heatmap per variable."""
    _setup_style()
    metric_keys = ["rmse_mean", "mae_mean", "bias_mean", "ms_ssim_mean",
                   "wasserstein_mean", "kl_mean", "q95_mean",
                   "extreme_bias_pct_mean", "corr_length", "psd_ratio"]
    nice_metric = {
        "rmse_mean": "RMSE", "mae_mean": "MAE", "bias_mean": "Bias",
        "ms_ssim_mean": "MS-SSIM", "wasserstein_mean": "Wasserstein",
        "kl_mean": "KL div", "q95_mean": "Q95 score",
        "extreme_bias_pct_mean": "Extreme bias %",
        "corr_length": "Corr. length", "psd_ratio": "PSD ratio",
    }

    for var in sorted({r["variable"] for r in all_results}):
        rows_all = [r for r in all_results if r["variable"] == var]
        if not rows_all:
            continue
        cols, col_labels = [], []
        for sc in CONFIG["scales"]:
            for sp in CONFIG["splits"]:
                match = [r for r in rows_all
                         if r["scale"] == sc and r["split"] == sp]
                if match:
                    cols.append(match[0])
                    col_labels.append(
                        f"{sc}x {SPLIT_LABELS.get(sp, sp).lower()}")

        if not cols:
            continue

        data = np.full((len(metric_keys), len(cols)), np.nan)
        for j, c in enumerate(cols):
            for i, k in enumerate(metric_keys):
                v = c.get(k, np.nan)
                if k == "extreme_bias_pct_mean" and not np.isnan(v):
                    v = np.clip(v, -100, 100)
                data[i, j] = v

        data_norm = np.zeros_like(data)
        for i in range(data.shape[0]):
            rv = data[i]
            rmin, rmax = np.nanmin(rv), np.nanmax(rv)
            if rmax > rmin:
                data_norm[i] = (rv - rmin) / (rmax - rmin)

        fig, ax = plt.subplots(figsize=(20, 8))
        im = ax.imshow(data_norm, cmap="plasma", aspect="auto")
        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels, rotation=45, ha="right")
        ax.set_yticks(range(len(metric_keys)))
        ax.set_yticklabels([nice_metric.get(k, k) for k in metric_keys])
        ax.set_title(
            f"Summary \u2014 {VAR_NICE.get(var, var)} ({prefix})\n"
            f"Extreme bias clipped to [-100, 100]%")
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.3g}", ha="center", va="center",
                            fontsize=8,
                            color="white" if data_norm[i, j] > 0.5
                            else "black")
        fig.colorbar(im, ax=ax, shrink=0.6, label="Normalised (row-wise)")
        fig.tight_layout()
        _save(fig, fig_dir / f"{prefix}_{var}_summary_heatmap.png")


def plot_multisplit_rmse(all_results: list[dict], prefix: str, fig_dir: Path):
    """Figure 8: Relative RMSE degradation (normalised to 2x baseline = 1).

    One figure with 1 x 3 subplots (splits). All variables overlaid.
    """
    _setup_style()
    variables = sorted({r["variable"] for r in all_results})
    splits = [s for s in CONFIG["splits"]
              if any(r["split"] == s for r in all_results)]

    var_colors = {v: c for v, c in zip(variables, ["#0077BB", "#EE7733", "#CC3311"])}
    var_markers = {v: m for v, m in zip(variables, ["o", "s", "^"])}

    fig, axes = plt.subplots(1, len(splits), figsize=(5.5 * len(splits), 5),
                             squeeze=False, sharey=True)
    fig.suptitle(f"Relative RMSE degradation ({prefix})\nNormalised: 2x = 1.0")
    for col, split in enumerate(splits):
        ax = axes[0, col]
        for var in variables:
            rows = sorted(
                [r for r in all_results
                 if r["variable"] == var and r["split"] == split],
                key=lambda r: r["scale"])
            if not rows:
                continue
            rmses = np.array([r.get("rmse_mean", 0) for r in rows])
            base = rmses[0] if rmses[0] > 0 else 1.0
            x = _scale_x([r["scale"] for r in rows])
            ax.plot(x, rmses / base, "-", marker=var_markers.get(var, "o"),
                    color=var_colors.get(var, "grey"), markersize=6,
                    label=VAR_NICE.get(var, var))
        ax.set_xticks(_scale_x(CONFIG["scales"]))
        ax.set_xticklabels(SCALE_LABELS)
        ax.set_xlabel("Downscaling factor")
        if col == 0:
            ax.set_ylabel("Relative RMSE (2x = 1.0)")
        ax.set_title(SPLIT_LABELS.get(split, split))
        ax.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    _save(fig, fig_dir / f"{prefix}_relative_rmse.png")


# ═════════════════════════════════════════════════════════════════════════════
# Orchestration
# ═════════════════════════════════════════════════════════════════════════════

def run_all(config: dict, evaluator, prefix: str = "bicubic",
            do_plots: bool = True, filter_var=None, filter_scale=None,
            filter_split=None):
    output_dir = Path(config["output_dir"])
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    variables = [filter_var] if filter_var else config["variables"]
    scales    = [filter_scale] if filter_scale else config["scales"]
    splits    = [filter_split] if filter_split else config["splits"]

    combos = [(v, sc, sp) for v in variables for sc in scales for sp in splits]
    all_results: list[dict] = []

    for var, scale, split in tqdm(combos, desc="Overall"):
        log.info("Evaluating %s / %s / %d×", split, var, scale)
        res = evaluate_split(evaluator, split, var, scale, config)
        if res:
            all_results.append(res)

            tbl = [(k, f"{v:.4g}" if isinstance(v, float) else str(v))
                   for k, v in sorted(res.items()) if not k.startswith("_")]
            print(tabulate(tbl, headers=["Metric", "Value"],
                           tablefmt="simple"), "\n")

    if not all_results:
        log.warning("No results collected.")
        return

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_rows = [{k: v for k, v in r.items() if not k.startswith("_")}
                for r in all_results]
    df = pd.DataFrame(csv_rows)
    df.to_csv(output_dir / f"{prefix}_metrics.csv", index=False)
    log.info("Saved %s", output_dir / f"{prefix}_metrics.csv")

    # ── Save NPZ ──────────────────────────────────────────────────────────
    psd_dict, vario_dict, fss_dict = {}, {}, {}
    for r in all_results:
        key = f"{r['variable']}_{r['split']}_{r['scale']}"
        if "_psd_true" in r:
            psd_dict[f"{key}_true"] = r["_psd_true"]
            psd_dict[f"{key}_pred"] = r["_psd_pred"]
        if "_vario_true" in r:
            vario_dict[f"{key}_true"] = r["_vario_true"]
            vario_dict[f"{key}_pred"] = r["_vario_pred"]
            vario_dict["lags"] = np.array(VARIOGRAM_LAGS)
        if "_fss_matrix" in r:
            fss_dict[key] = r["_fss_matrix"]

    if psd_dict:
        np.savez(output_dir / f"{prefix}_psd.npz", **psd_dict)
    if vario_dict:
        np.savez(output_dir / f"{prefix}_variogram.npz", **vario_dict)
    if fss_dict:
        np.savez(output_dir / f"{prefix}_fss.npz", **fss_dict)

    # ── Human-readable summary ────────────────────────────────────────────
    with open(output_dir / f"{prefix}_summary.txt", "w") as f:
        for var in sorted({r["variable"] for r in all_results}):
            f.write(f"\n{'='*80}\n  {var.upper()}\n{'='*80}\n\n")
            for split in sorted({r["split"] for r in all_results}):
                rows = [r for r in all_results
                        if r["variable"] == var and r["split"] == split]
                if not rows:
                    continue
                rows.sort(key=lambda r: r["scale"])
                header = ["Scale", "RMSE", "MAE", "Bias", "MS-SSIM",
                          "Wass.", "KL", "Q95", "Ext.bias%", "CorrLen"]
                tbl = []
                for r in rows:
                    tbl.append([
                        f"{r['scale']}×",
                        f"{r.get('rmse_mean',0):.4f}",
                        f"{r.get('mae_mean',0):.4f}",
                        f"{r.get('bias_mean',0):.4f}",
                        f"{r.get('ms_ssim_mean',0):.4f}",
                        f"{r.get('wasserstein_mean',0):.4f}",
                        f"{r.get('kl_mean',0):.4f}",
                        f"{r.get('q95_mean',0):.4f}",
                        f"{r.get('extreme_bias_pct_mean',0):.2f}",
                        f"{r.get('corr_length',0):.1f}",
                    ])
                f.write(f"  Split: {split}\n")
                f.write(tabulate(tbl, headers=header, tablefmt="simple"))
                f.write("\n\n")
    log.info("Saved %s", output_dir / f"{prefix}_summary.txt")

    # ── Plots ─────────────────────────────────────────────────────────────
    if do_plots:
        log.info("Generating figures …")
        plot_tier1(all_results, prefix, fig_dir)
        plot_tier2(all_results, prefix, fig_dir)
        plot_psd(all_results, prefix, fig_dir)
        plot_variogram(all_results, prefix, fig_dir)
        plot_fss(all_results, prefix, fig_dir)
        plot_condvar(all_results, prefix, fig_dir)
        plot_summary_heatmap(all_results, prefix, fig_dir)
        plot_multisplit_rmse(all_results, prefix, fig_dir)
        log.info("All figures saved to %s", fig_dir)


# ═════════════════════════════════════════════════════════════════════════════
# Comparison mode (bicubic + model family)
# ═════════════════════════════════════════════════════════════════════════════

def _parse_scale_checkpoint_map(spec: str) -> dict[int, str]:
    """
    Parse ``"2=path,4=path,8=path,16=path,32=path"`` into {scale: path}.
    """
    out: dict[int, str] = {}
    if not spec:
        return out
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(
                f"Invalid checkpoint mapping '{chunk}'. Expected scale=path.")
        s_str, p_str = chunk.split("=", 1)
        scale = int(s_str.strip())
        path = p_str.strip()
        if not path:
            raise ValueError(f"Missing checkpoint path for scale {scale}.")
        out[scale] = path
    return out


def _parse_compare_model_maps(spec: str) -> dict[str, dict[int, str]]:
    """
    Parse:
      "u-net:2=a.pt,4=b.pt;cgan:2=c.pt,4=d.pt"
    into:
      {"u-net": {2: "a.pt", 4: "b.pt"}, "cgan": {2: "c.pt", 4: "d.pt"}}
    """
    out: dict[str, dict[int, str]] = {}
    if not spec:
        return out
    for block in spec.split(";"):
        block = block.strip()
        if not block:
            continue
        if ":" not in block:
            raise ValueError(
                f"Invalid model mapping '{block}'. Expected '<model>:<scale=path,...>'.")
        model_label, map_spec = block.split(":", 1)
        model_label = model_label.strip()
        if not model_label:
            raise ValueError(f"Missing model label in '{block}'.")
        out[model_label] = _parse_scale_checkpoint_map(map_spec.strip())
    return out


def _x_ticks_from_rows(rows: list[dict[str, Any]]) -> list[int]:
    return sorted({r["scale"] for r in rows})


def _parse_compare_scale_list(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out or None


def _preferred_learned_model_order(learned_models: list[str]) -> list[str]:
    preferred = ["u-net", "cgan", "diffusion"]
    ordered = [m for m in preferred if m in learned_models]
    rest = sorted(m for m in learned_models if m not in ordered)
    return ordered + rest


def _parse_model_color_map(spec: str) -> dict[str, str]:
    """
    Parse:
      "u-net=red,cgan=green,diffusion=purple"
    into {"u-net": "red", ...}
    """
    out: dict[str, str] = {}
    if not spec:
        return out
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(
                f"Invalid color mapping '{chunk}'. Expected '<model>=<color>'.")
        k, v = chunk.split("=", 1)
        key = k.strip()
        val = v.strip()
        if not key or not val:
            raise ValueError(f"Invalid color mapping '{chunk}'.")
        out[key] = val
    return out


def _collect_compare_results(
    config: dict,
    variable: str,
    split: str,
    model_ckpt_maps: dict[str, dict[int, str]],
    device: str,
    baseline_label: str,
) -> list[dict[str, Any]]:
    """
    Evaluate bicubic and model checkpoints for one split/variable across scales.
    Returns rows with an added ``model`` field.
    """
    scales = config["scales"]
    all_rows: list[dict[str, Any]] = []

    for scale in scales:
        log.info("Evaluating %s / %s / %dx — %s", split, variable, scale, baseline_label)
        base_eval = BicubicEvaluator()
        base_row = evaluate_split(base_eval, split, variable, scale, config)
        if base_row:
            base_row["model"] = baseline_label
            all_rows.append(base_row)

        for model_label, scale_ckpt_map in model_ckpt_maps.items():
            ckpt = scale_ckpt_map.get(scale)
            if ckpt is None:
                log.warning(
                    "No model checkpoint provided for %s at %dx; skipping.",
                    model_label, scale,
                )
                continue

            log.info("Evaluating %s / %s / %dx — %s", split, variable, scale, model_label)
            try:
                model_eval = ModelEvaluator.from_checkpoint(ckpt, device=device)
            except FileNotFoundError:
                log.warning(
                    "Checkpoint not found for %s at %dx: %s — skipping.",
                    model_label, scale, ckpt,
                )
                continue
            model_row = evaluate_split(model_eval, split, variable, scale, config)
            if model_row:
                model_row["model"] = model_label
                all_rows.append(model_row)

    return all_rows


def _plot_compare_overview_rmse(
    rows: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_colors: dict[str, str],
):
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title(f"RMSE comparison — {VAR_NICE.get(variable, variable)} / {SPLIT_LABELS.get(split, split)}")
    for model_name in sorted({r["model"] for r in rows}):
        model_rows = sorted(
            [r for r in rows if r["model"] == model_name],
            key=lambda r: r["scale"],
        )
        if not model_rows:
            continue
        x = _scale_x([r["scale"] for r in model_rows])
        y = np.array([r.get("rmse_mean", np.nan) for r in model_rows], dtype=float)
        c = model_colors.get(model_name, "grey")
        ax.plot(x, y, "-o", color=c, linewidth=2, markersize=6, label=model_name)
    ax.set_xticks(_scale_x(CONFIG["scales"]))
    ax.set_xticklabels(SCALE_LABELS)
    ax.set_xlabel("Downscaling factor")
    ax.set_ylabel(f"RMSE ({VAR_UNITS.get(variable, '')})")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_path)


def _plot_compare_relative_rmse(
    rows: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_colors: dict[str, str],
):
    _setup_style()
    x_ticks = _x_ticks_from_rows(rows)
    ref_lbl = f"{x_ticks[0]}x" if x_ticks else "min scale"
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title(
        f"Relative RMSE (normalised to {ref_lbl}) — {VAR_NICE.get(variable, variable)} / "
        f"{SPLIT_LABELS.get(split, split)}"
    )
    for model_name in sorted({r["model"] for r in rows}):
        model_rows = sorted(
            [r for r in rows if r["model"] == model_name],
            key=lambda r: r["scale"],
        )
        if not model_rows:
            continue
        rmses = np.array([r.get("rmse_mean", np.nan) for r in model_rows], dtype=float)
        base = rmses[0] if np.isfinite(rmses[0]) and rmses[0] > 0 else 1.0
        x = _scale_x([r["scale"] for r in model_rows])
        y = rmses / base
        c = model_colors.get(model_name, "grey")
        ax.plot(x, y, "-o", color=c, linewidth=2, markersize=6, label=model_name)
    ax.set_xticks(_scale_x(x_ticks))
    ax.set_xticklabels([f"{s}x" for s in x_ticks])
    ax.set_xlabel("Downscaling factor")
    ax.set_ylabel("Relative RMSE (2x = 1.0)")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_path)


def _plot_compare_tier1(
    rows: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_colors: dict[str, str],
):
    _setup_style()
    x_ticks = _x_ticks_from_rows(rows)
    xtick_labels = [f"{s}x" for s in x_ticks]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(f"Tier-1 comparison — {VAR_NICE.get(variable, variable)} / {SPLIT_LABELS.get(split, split)}")
    metrics = [
        ("rmse", f"RMSE ({VAR_UNITS.get(variable, '')})"),
        ("mae", f"MAE ({VAR_UNITS.get(variable, '')})"),
        ("bias", f"Bias ({VAR_UNITS.get(variable, '')})"),
        ("ms_ssim", "MS-SSIM"),
    ]
    for ax, (key, ylab) in zip(axes.flat, metrics):
        for model_name in sorted({r["model"] for r in rows}):
            model_rows = sorted(
                [r for r in rows if r["model"] == model_name],
                key=lambda r: r["scale"],
            )
            if not model_rows:
                continue
            x = _scale_x([r["scale"] for r in model_rows])
            means = np.array([r.get(f"{key}_mean", np.nan) for r in model_rows], dtype=float)
            stds = np.array([r.get(f"{key}_std", 0.0) for r in model_rows], dtype=float)
            c = model_colors.get(model_name, "grey")
            ax.plot(x, means, "-o", color=c, markersize=5, linewidth=2, label=model_name)
            ax.fill_between(x, means - stds, means + stds, color=c, alpha=0.12)
        ax.set_xticks(_scale_x(x_ticks))
        ax.set_xticklabels(xtick_labels)
        ax.set_xlabel("Downscaling factor")
        ax.set_ylabel(ylab)
        ax.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, out_path)


def _plot_compare_highfreq_deficit(
    rows: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_colors: dict[str, str],
):
    """
    High-frequency power vs truth from PSD tails:
      deficit = mean(pred_tail) / mean(true_tail) - 1
    where tail is the top 25% of frequencies (excluding k=0).
    Zero means matched tail power; positive means the model is over-powered
    in the tail; negative means under-powered vs truth.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title(
        f"High-frequency power deficit — {VAR_NICE.get(variable, variable)} / "
        f"{SPLIT_LABELS.get(split, split)}"
    )
    for model_name in sorted({r["model"] for r in rows}):
        model_rows = sorted(
            [r for r in rows if r["model"] == model_name and "_psd_true" in r],
            key=lambda r: r["scale"],
        )
        if not model_rows:
            continue
        x_vals = []
        deficits = []
        for r in model_rows:
            pt = np.asarray(r["_psd_true"], dtype=float)
            pp = np.asarray(r["_psd_pred"], dtype=float)
            n = min(len(pt), len(pp))
            if n < 8:
                continue
            pt = pt[1:n]
            pp = pp[1:n]
            tail_start = int(0.75 * len(pt))
            ptt = pt[tail_start:]
            ppt = pp[tail_start:]
            ratio = float(np.mean(ppt) / (np.mean(ptt) + 1e-12))
            deficits.append(ratio - 1.0)
            x_vals.append(r["scale"])
        if not x_vals:
            continue
        c = model_colors.get(model_name, "grey")
        ax.plot(_scale_x(x_vals), deficits, "-o", color=c, linewidth=2, markersize=6, label=model_name)
    # pred/true == 1 → no tail power surplus or deficit
    ax.axhline(0.0, color="grey", linestyle="--", linewidth=1)
    x_ticks = _x_ticks_from_rows(rows)
    ax.set_xticks(_scale_x(x_ticks))
    ax.set_xticklabels([f"{s}x" for s in x_ticks])
    ax.set_xlabel("Downscaling factor")
    ax.set_ylabel(
        "Deficit (0 = match; + means over-powered, - means under-powered)"
    )
    ax.legend()
    fig.tight_layout()
    _save(fig, out_path)


def _plot_compare_cdf(
    rows: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_colors: dict[str, str],
):
    _setup_style()
    models = sorted({r["model"] for r in rows})
    scales = sorted({r["scale"] for r in rows})
    fig, axes = plt.subplots(
        1, len(scales),
        figsize=(4.2 * max(len(scales), 1), 4.8),
        squeeze=False, sharey=True,
    )
    fig.suptitle(f"CDF by scale (models overlaid) — {VAR_NICE.get(variable, variable)} / {SPLIT_LABELS.get(split, split)}")

    for col, sc in enumerate(scales):
        ax = axes[0, col]
        scale_rows = [r for r in rows if r["scale"] == sc and "_reservoir_true" in r]
        if not scale_rows:
            continue

        # Plot one representative "true" CDF (same dataset distribution across models).
        yt = np.asarray(scale_rows[0]["_reservoir_true"], dtype=float)
        if yt.size >= 20:
            yt = np.sort(yt)
            ft = np.linspace(0, 1, len(yt))
            ax.plot(yt, ft, "-", color="black", alpha=0.7, linewidth=1.5, label="true")

        for model_name in models:
            row = next((r for r in scale_rows if r["model"] == model_name), None)
            if row is None:
                continue
            yp = np.asarray(row["_reservoir_pred"], dtype=float)
            if yp.size < 20:
                continue
            yp = np.sort(yp)
            fp = np.linspace(0, 1, len(yp))
            c = model_colors.get(model_name, "grey")
            ax.plot(yp, fp, "--", color=c, linewidth=1.8, label=model_name)

        ax.set_title(f"{sc}x")
        ax.set_xlabel(f"{VAR_NICE.get(variable, variable)} ({VAR_UNITS.get(variable, '')})")
        ax.set_ylabel("CDF")
        ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, out_path)


def _plot_compare_condvar(
    rows: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_colors: dict[str, str],
):
    _setup_style()
    models = sorted({r["model"] for r in rows})
    scales = sorted({r["scale"] for r in rows})
    fig, axes = plt.subplots(
        1, len(scales),
        figsize=(4.2 * max(len(scales), 1), 4.8),
        squeeze=False, sharey=False,
    )
    fig.suptitle(
        f"Conditional variance by scale (models overlaid) — "
        f"{VAR_NICE.get(variable, variable)} / {SPLIT_LABELS.get(split, split)}"
    )

    for col, sc in enumerate(scales):
        ax = axes[0, col]
        scale_rows = [r for r in rows if r["scale"] == sc and "_condvar" in r]
        if not scale_rows:
            continue

        # Plot one representative true conditional std.
        rep = next((r for r in scale_rows if r.get("_condvar", {}).get("bin_centers")), None)
        if rep is not None:
            cv = rep["_condvar"]
            bc = np.array(cv["bin_centers"], dtype=float)
            std_y = np.array(cv["std_y"], dtype=float)
            ax.plot(bc, std_y, "-", color="black", alpha=0.7, linewidth=1.5, label="true std")

        for model_name in models:
            row = next(
                (r for r in scale_rows if r["model"] == model_name and r.get("_condvar", {}).get("bin_centers")),
                None,
            )
            if row is None:
                continue
            cv = row["_condvar"]
            bc = np.array(cv["bin_centers"], dtype=float)
            std_yh = np.array(cv["std_yh"], dtype=float)
            c = model_colors.get(model_name, "grey")
            ax.plot(bc, std_yh, "--", color=c, linewidth=1.8, label=model_name)

        ax.set_title(f"{sc}x")
        ax.set_xlabel(f"{VAR_NICE.get(variable, variable)} ({VAR_UNITS.get(variable, '')})")
        ax.set_ylabel("Conditional std")
        ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, out_path)


def _collect_compare_samples(
    config: dict,
    variable: str,
    split: str,
    model_ckpt_maps: dict[str, dict[int, str]],
    device: str,
    diffusion_ensemble: int = 3,
) -> list[dict[str, Any]]:
    """
    Collect one representative sample per scale for side-by-side plotting.
    Diffusion models return multiple stochastic samples (``diffusion_ensemble``);
    other models return a single prediction.
    """
    from scripts.models import DiffusionModel

    with open(config["stats_path"]) as f:
        stats = json.load(f)
    mc = MetricsComputer(stats, variable)

    samples: list[dict[str, Any]] = []
    for sc in config["scales"]:
        ds = AORCDataset(
            config["processed_dir"], split, [variable], sc,
            mode="full", augment=False,
        )
        if len(ds) == 0:
            continue
        # Use DataLoader(batch_size=1) so sample tensors match model evaluation shape.
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=False)
        raw = next(iter(loader))[variable]
        y_norm = raw["y"].squeeze().numpy()
        yh_norm = raw["y_hat"].squeeze().numpy()
        y_true = mc.denormalize(y_norm)
        y_bicubic = mc.denormalize(yh_norm)

        model_preds: dict[str, Any] = {}
        for model_label, scale_ckpt_map in model_ckpt_maps.items():
            ckpt = scale_ckpt_map.get(sc)
            if not ckpt:
                continue
            model_eval = ModelEvaluator.from_checkpoint(ckpt, device=device)
            b = {k: v.to(model_eval.device) for k, v in raw.items()
                 if hasattr(v, "to")}
            if isinstance(model_eval.model, DiffusionModel) and diffusion_ensemble > 1:
                with torch.no_grad():
                    t = model_eval.model.get_prediction(
                        b, n_samples=diffusion_ensemble, return_separate=True,
                    )
                t = t.float().cpu().numpy()
                # (K, B, 1, H, W) with B=1
                if t.ndim == 5:
                    t = t[:, 0, 0, :, :]
                elif t.ndim == 4:
                    t = t[:, 0, :, :]
                segs: list[np.ndarray] = [
                    mc.denormalize(t[i]) for i in range(t.shape[0])
                ]
                model_preds[model_label] = segs
            else:
                model_pred_norm = model_eval.get_prediction(raw)
                model_preds[model_label] = mc.denormalize(model_pred_norm)

        samples.append(
            {
                "scale": sc,
                "y_true": y_true,
                "y_bicubic": y_bicubic,
                "y_models": model_preds,
            }
        )
    return samples


def _compare_sample_panels(
    s: dict[str, Any],
    model_labels: list[str],
) -> tuple[
    list[tuple[np.ndarray, str, str, float, float]],
    list[tuple[np.ndarray | None, str, float | None]],
]:
    """Build (predictions row, residual row) for one scale."""
    y = s["y_true"]
    yb = s["y_bicubic"]
    model_preds = s.get("y_models", {})
    pred_lo = float(np.nanmin(y))
    pred_hi = float(np.nanmax(y))
    ordered = _preferred_learned_model_order(model_labels)

    row0: list[tuple[np.ndarray, str, str, float, float]] = [
        (y, "Truth", "YlGnBu", pred_lo, pred_hi),
        (yb, "Bicubic", "YlGnBu", pred_lo, pred_hi),
    ]
    r_b = yb - y
    vb = float(np.nanmax(np.abs(r_b))) or 1.0
    row0_res: list[tuple[np.ndarray | None, str, float | None]] = [
        (None, "", None),  # blank under truth
        (r_b, "Bicubic", vb),
    ]
    for ml in ordered:
        pred = model_preds.get(ml, np.full_like(y, np.nan))
        if isinstance(pred, list):
            for j, p in enumerate(pred):
                row0.append((p, f"Diffusion {j + 1}", "YlGnBu", pred_lo, pred_hi))
                rp = p - y
                vr = float(np.nanmax(np.abs(rp))) or 1.0
                row0_res.append((rp, f"Diffusion res. {j + 1}", vr))
        else:
            short = "U-Net" if ml == "u-net" else (
                "cGAN" if ml == "cgan" else str(ml)
            )
            row0.append((pred, short, "YlGnBu", pred_lo, pred_hi))
            rp = pred - y
            vr = float(np.nanmax(np.abs(rp))) or 1.0
            row0_res.append((rp, f"{short} res.", vr))

    ncols = max(len(row0), len(row0_res))
    while len(row0) < ncols:
        row0.append((
            np.full_like(y, np.nan), "", "YlGnBu", pred_lo, pred_hi,
        ))
    while len(row0_res) < ncols:
        row0_res.append((None, "", None))
    return row0, row0_res


def _plot_compare_sample_outputs(
    samples: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_labels: list[str],
):
    if not samples:
        return
    _setup_style()
    samples_sorted = sorted(samples, key=lambda x: x["scale"])
    all_pairs: list[
        tuple[
            list[tuple[np.ndarray, str, str, float, float]],
            list[tuple[np.ndarray | None, str, float | None]],
        ]
    ] = [
        _compare_sample_panels(s, model_labels) for s in samples_sorted
    ]
    ncols = max(max(len(t[0]), len(t[1])) for t in all_pairs) if all_pairs else 0
    n_blocks = len(samples_sorted)
    nrows = 2 * n_blocks
    y_ref = samples_sorted[0]["y_true"]
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(2.5 * ncols, 2.2 * nrows), squeeze=False
    )
    su = (
        f"Sample outputs — {VAR_NICE.get(variable, variable)} / "
        f"{SPLIT_LABELS.get(split, split)} (residuals = prediction − truth)"
    )
    fig.suptitle(su, fontsize=11)

    for bi, s in enumerate(samples_sorted):
        row0, row0_res = all_pairs[bi]
        if len(row0) < ncols:
            pl, ph = float(np.nanmin(s["y_true"])), float(np.nanmax(s["y_true"]))
            row0 = row0 + (ncols - len(row0)) * [
                (np.full_like(y_ref, np.nan), "", "YlGnBu", pl, ph),
            ]
        if len(row0_res) < ncols:
            row0_res = row0_res + (ncols - len(row0_res)) * [
                (None, "", None),
            ]
        r0, r1 = 2 * bi, 2 * bi + 1
        for j in range(ncols):
            arr, title, cmap, lo, hi = row0[j]
            ax = axes[r0, j]
            if not title or np.all(np.isnan(arr)):
                ax.axis("off")
                continue
            im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi, origin="upper")
            ax.set_title(
                f"{s['scale']}x — {title}" if n_blocks > 1 else title,
                fontsize=8,
            )
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for j in range(ncols):
            arr, title, vlim = row0_res[j]
            ax = axes[r1, j]
            if vlim is None or not title:
                ax.axis("off")
                continue
            if arr is None or np.all(np.isnan(arr)):
                ax.axis("off")
                continue
            im = ax.imshow(
                arr, cmap="coolwarm", vmin=-vlim, vmax=vlim, origin="upper"
            )
            ax.set_title(title, fontsize=7)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, out_path)


def _plot_compare_variogram(
    rows: list[dict[str, Any]],
    out_path: Path,
    variable: str,
    split: str,
    model_colors: dict[str, str],
):
    _setup_style()
    models = sorted({r["model"] for r in rows})
    scales = sorted({r["scale"] for r in rows})
    fig, axes = plt.subplots(
        1, len(scales),
        figsize=(4.2 * max(len(scales), 1), 4.8),
        squeeze=False, sharey=True,
    )
    fig.suptitle(
        f"Variogram by scale (models overlaid) — "
        f"{VAR_NICE.get(variable, variable)} / {SPLIT_LABELS.get(split, split)}"
    )

    for col, sc in enumerate(scales):
        ax = axes[0, col]
        scale_rows = [r for r in rows if r["scale"] == sc and "_vario_true" in r]
        if not scale_rows:
            continue

        rep = scale_rows[0]
        ax.plot(VARIOGRAM_LAGS, rep["_vario_true"], "-", color="black", linewidth=1.4, alpha=0.7, label="true")

        for model_name in models:
            row = next((r for r in scale_rows if r["model"] == model_name), None)
            if row is None:
                continue
            c = model_colors.get(model_name, "grey")
            ax.plot(VARIOGRAM_LAGS, row["_vario_pred"], "--", color=c, linewidth=1.8, label=model_name)

        ax.set_title(f"{sc}x")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Lag (pixels)")
        ax.legend(fontsize=8)
        if col == 0:
            ax.set_ylabel(f"Variogram ({VAR_UNITS.get(variable, '')}$^2$)")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, out_path)


def _save_compare_pdf(image_paths: list[Path], pdf_path: Path):
    valid_imgs = [p for p in image_paths if p.exists()]
    if not valid_imgs:
        log.warning("No comparison images found; skipping PDF.")
        return
    try:
        from PIL import Image
    except Exception as exc:
        log.warning("Pillow not available; skipping PDF export: %s", exc)
        return

    pages = [Image.open(p).convert("RGB") for p in valid_imgs]
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(pdf_path, save_all=True, append_images=pages[1:])
    for pg in pages:
        pg.close()
    log.info("Saved comparison PDF to %s", pdf_path)


def run_compare_mode(
    config: dict,
    variable: str,
    split: str,
    model_ckpt_maps: dict[str, dict[int, str]],
    device: str,
    output_prefix: str,
    baseline_label: str,
    baseline_color: str,
    model_colors_override: dict[str, str] | None = None,
    compare_scales: list[int] | None = None,
    compare_diffusion_samples: int = 3,
    from_csv: "Path | None" = None,
):
    if compare_scales is not None:
        config = {**config, "scales": list(compare_scales)}
    out_dir = Path(config["output_dir"])
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    if from_csv is not None:
        import pandas as _pd
        rows = _pd.read_csv(from_csv).to_dict("records")
        log.info("Loaded %d rows from %s", len(rows), from_csv)
    else:
        rows = _collect_compare_results(
            config=config,
            variable=variable,
            split=split,
            model_ckpt_maps=model_ckpt_maps,
            device=device,
            baseline_label=baseline_label,
        )
    if not rows:
        log.warning("No comparison results were collected.")
        return

    # Okabe-Ito colorblind-safe palette (safe for red-green colorblindness)
    color_cycle = ["#E69F00", "#56B4E9", "#D55E00", "#009E73", "#CC79A7", "#0072B2", "#F0E442"]
    model_colors = {baseline_label: baseline_color}
    learned_models = sorted({r["model"] for r in rows if r["model"] != baseline_label})
    for i, name in enumerate(learned_models):
        model_colors[name] = color_cycle[i % len(color_cycle)]
    if model_colors_override:
        for k, v in model_colors_override.items():
            model_colors[k] = v

    # Save tabular outputs
    csv_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    df = pd.DataFrame(csv_rows)
    csv_path = out_dir / f"{output_prefix}_metrics.csv"
    df.to_csv(csv_path, index=False)
    log.info("Saved %s", csv_path)

    # Save compact summary text
    txt_path = out_dir / f"{output_prefix}_summary.txt"
    with open(txt_path, "w") as f:
        compared_models = ", ".join([baseline_label] + learned_models)
        f.write(f"Comparison: {compared_models}\n")
        f.write(f"Variable: {variable}\nSplit: {split}\n\n")
        for model_name in [baseline_label] + learned_models:
            model_rows = sorted([r for r in rows if r["model"] == model_name], key=lambda r: r["scale"])
            if not model_rows:
                continue
            f.write(f"{model_name}\n")
            tbl = []
            for r in model_rows:
                tbl.append([
                    f"{r['scale']}x",
                    f"{r.get('rmse_mean', np.nan):.4f}",
                    f"{r.get('mae_mean', np.nan):.4f}",
                    f"{r.get('bias_mean', np.nan):.4f}",
                    f"{r.get('ms_ssim_mean', np.nan):.4f}",
                ])
            f.write(tabulate(tbl, headers=["Scale", "RMSE", "MAE", "Bias", "MS-SSIM"], tablefmt="simple"))
            f.write("\n\n")
    log.info("Saved %s", txt_path)

    # Figure pages (ordered for the combined PDF)
    page1 = fig_dir / f"{output_prefix}_page1_relative_rmse.png"
    page2 = fig_dir / f"{output_prefix}_page2_tier1_2x2.png"
    page3 = fig_dir / f"{output_prefix}_page3_variogram_models.png"
    page4 = fig_dir / f"{output_prefix}_page4_highfreq_deficit.png"
    page5 = fig_dir / f"{output_prefix}_page5_cdf_models.png"
    page6 = fig_dir / f"{output_prefix}_page6_conditional_variance_models.png"
    page7 = fig_dir / f"{output_prefix}_page7_sample_outputs.png"

    _plot_compare_relative_rmse(rows, page1, variable, split, model_colors)
    _plot_compare_tier1(rows, page2, variable, split, model_colors)
    _plot_compare_variogram(rows, page3, variable, split, model_colors)
    _plot_compare_highfreq_deficit(rows, page4, variable, split, model_colors)
    _plot_compare_cdf(rows, page5, variable, split, model_colors)
    _plot_compare_condvar(rows, page6, variable, split, model_colors)

    if from_csv is None:
        sample_rows = _collect_compare_samples(
            config=config,
            variable=variable,
            split=split,
            model_ckpt_maps=model_ckpt_maps,
            device=device,
            diffusion_ensemble=compare_diffusion_samples,
        )
        _plot_compare_sample_outputs(
            sample_rows,
            page7,
            variable,
            split,
            _preferred_learned_model_order(list(learned_models)),
        )
        pdf_pages = [page1, page2, page3, page4, page5, page6, page7]
    else:
        pdf_pages = [page1, page2, page3, page4, page5, page6]

    pdf_path = fig_dir / f"{output_prefix}.pdf"
    _save_compare_pdf(pdf_pages, pdf_path)


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Evaluate downscaling models")
    parser.add_argument("--split", default=None)
    parser.add_argument("--variable", default=None)
    parser.add_argument("--scale", type=int, default=None)
    parser.add_argument("--no-plots", action="store_true", dest="no_plots")
    parser.add_argument("--n-samples", type=int, default=None, dest="n_samples")
    parser.add_argument("--model-checkpoint", default=None, dest="model_checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--compare-unet-checkpoints",
        default=None,
        dest="compare_unet_checkpoints",
        help=("Single-call compare mode. Provide scale->checkpoint mapping, e.g. "
              "'2=ckpt2.pt,4=ckpt4.pt,8=ckpt8.pt,16=ckpt16.pt,32=ckpt32.pt'."),
    )
    parser.add_argument(
        "--compare-model-checkpoints",
        default=None,
        dest="compare_model_checkpoints",
        help=(
            "Multi-model compare mode. Format: "
            "'u-net:2=a.pt,4=b.pt,8=c.pt,16=d.pt,32=e.pt;"
            "cgan:2=f.pt,4=g.pt,8=h.pt,16=i.pt,32=j.pt;"
            "diffusion:2=k.pt,...'"
        ),
    )
    parser.add_argument("--compare-split", default="test_ood", dest="compare_split")
    parser.add_argument("--compare-variable", default="temp", dest="compare_variable")
    parser.add_argument("--compare-prefix", default="bicubic_vs_unet_temp_ood", dest="compare_prefix")
    parser.add_argument("--baseline-label", default="bicubic", dest="baseline_label")
    parser.add_argument("--model-label", default="u-net", dest="model_label")
    parser.add_argument("--baseline-color", default="#999999", dest="baseline_color")
    parser.add_argument("--model-color", default="red", dest="model_color")
    parser.add_argument(
        "--compare-model-colors",
        default=None,
        dest="compare_model_colors",
        help="Optional overrides: 'u-net=red,cgan=green,diffusion=purple'",
    )
    parser.add_argument(
        "--compare-scales",
        default=None,
        dest="compare_scales",
        help="Comma-separated factors to evaluate in compare mode (e.g. '8' or '4,8'). "
        "Default: all scales in CONFIG.",
    )
    parser.add_argument(
        "--compare-diffusion-samples",
        type=int,
        default=3,
        dest="compare_diffusion_samples",
        help="Stochastic diffusion draws for the sample figure (page 7).",
    )
    parser.add_argument(
        "--plot-from-csv",
        default=None,
        dest="plot_from_csv",
        metavar="PATH",
        help="Load metrics from an existing CSV and re-plot pages 1-6 without GPU inference.",
    )
    args = parser.parse_args()

    config = dict(CONFIG)
    if args.n_samples is not None:
        config["n_samples"] = args.n_samples
    config["device"] = args.device

    if args.compare_model_checkpoints or args.compare_unet_checkpoints or args.plot_from_csv:
        if args.compare_model_checkpoints:
            model_maps = _parse_compare_model_maps(args.compare_model_checkpoints)
        elif args.compare_unet_checkpoints:
            # Backward-compatible single-model compare mode.
            model_maps = {
                args.model_label: _parse_scale_checkpoint_map(args.compare_unet_checkpoints)
            }
        else:
            # plot-from-csv only: no inference needed, model_maps unused.
            model_maps = {}
        color_overrides = _parse_model_color_map(args.compare_model_colors) if args.compare_model_colors else {}
        if (not args.compare_model_checkpoints
                and args.model_label and args.model_color
                and args.model_label not in color_overrides):
            # Preserve legacy args only for single-model (--compare-unet-checkpoints) invocations.
            color_overrides[args.model_label] = args.model_color

        run_compare_mode(
            config=config,
            variable=args.compare_variable,
            split=args.compare_split,
            model_ckpt_maps=model_maps,
            device=args.device,
            output_prefix=args.compare_prefix,
            baseline_label=args.baseline_label,
            baseline_color=args.baseline_color,
            model_colors_override=color_overrides,
            compare_scales=_parse_compare_scale_list(args.compare_scales),
            compare_diffusion_samples=args.compare_diffusion_samples,
            from_csv=Path(args.plot_from_csv) if args.plot_from_csv else None,
        )
        return

    if args.model_checkpoint is not None:
        evaluator = ModelEvaluator.from_checkpoint(
            args.model_checkpoint, args.device)
        prefix = Path(args.model_checkpoint).stem
    else:
        evaluator = BicubicEvaluator()
        prefix = "bicubic"

    run_all(
        config, evaluator, prefix=prefix,
        do_plots=not args.no_plots,
        filter_var=args.variable,
        filter_scale=args.scale,
        filter_split=args.split,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    main()
