#!/usr/bin/env python
"""Generate 9 publication-quality figures for the bicubic baseline.

Self-contained: runs evaluation from the AORCDataset directly, then plots.
Outputs 9 PNGs + a combined PDF into eval_results/figures/.

Usage:
    python scripts/replot.py
    python scripts/replot.py --n-samples 50   # quick test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from skimage.metrics import structural_similarity as ssim_fn
from tqdm import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.dataset import AORCDataset  # noqa: E402

log = logging.getLogger("replot")

# ═════════════════════════════════════════════════════════════════════════════
# Global constants
# ═════════════════════════════════════════════════════════════════════════════

PROCESSED_DIR = _PROJECT_ROOT / "processed"
STATS_PATH    = PROCESSED_DIR / "stats.json"
OUT_DIR       = _PROJECT_ROOT / "eval_results"
FIG_DIR       = OUT_DIR / "figures"

SPLITS  = ["test_temporal", "test_spatial", "test_ood"]
SLABELS = {"test_temporal": "Temporal",
           "test_spatial":  "Spatial",
           "test_ood":      "OOD"}
SCOLORS = {"test_temporal": "#0077BB",
           "test_spatial":  "#EE7733",
           "test_ood":      "#CC3311"}

VARS    = ["precip", "humidity", "temp"]
VLABELS = {"precip": "Precipitation",
           "humidity": "Humidity",
           "temp": "Temperature"}
VUNITS  = {"precip": "mm", "humidity": "%", "temp": "\u00b0C"}
VCOLORS  = {"precip": "#EE7733", "humidity": "#0077BB", "temp": "#CC3311"}
VMARKERS = {"precip": "s", "humidity": "o", "temp": "^"}
VCMAPS   = {"precip": "YlGnBu", "humidity": "RdYlBu_r", "temp": "RdBu_r"}

SCALES = [2, 4, 8, 16, 32]
SCALE_LABELS = ["2\u00d7", "4\u00d7", "8\u00d7", "16\u00d7", "32\u00d7"]
SCALE_COLORS = {s: cm.viridis(i / 4) for i, s in enumerate(SCALES)}

VARIO_SCALES  = [4, 8, 32]
VARIO_COLORS  = {4: "#3B0F70", 8: "#2A788E", 32: "#7AD151"}
VARIOGRAM_LAGS = [1, 2, 4, 8, 16, 32, 64]
FIELD_SIZE = 512

# ═════════════════════════════════════════════════════════════════════════════
# Style
# ═════════════════════════════════════════════════════════════════════════════

def _apply_style():
    plt.rcParams.update({
        "font.family":       "serif",
        "font.size":         12,
        "axes.labelsize":    13,
        "axes.titlesize":    14,
        "legend.fontsize":   11,
        "xtick.labelsize":   11,
        "ytick.labelsize":   11,
        "figure.dpi":        150,
        "savefig.dpi":       300,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    log.info("  saved %s", path.name)
    return fig


# ═════════════════════════════════════════════════════════════════════════════
# Unit helpers
# ═════════════════════════════════════════════════════════════════════════════

def _load_stats() -> dict:
    with open(STATS_PATH) as f:
        return json.load(f)


def _denorm(x_norm: np.ndarray, var: str, stats: dict) -> np.ndarray:
    s = stats[var]
    x = x_norm * s["std"] + s["mean"]
    if var == "precip":
        x = np.expm1(x)
        x = np.clip(x, 0.0, None)
    return x.astype(np.float32)


def to_display_units(x_phys: np.ndarray, var: str) -> np.ndarray:
    if var == "temp":
        return x_phys - 273.15
    elif var == "humidity":
        return x_phys * 100.0
    return x_phys


def _denorm_display(x_norm: np.ndarray, var: str, stats: dict) -> np.ndarray:
    return to_display_units(_denorm(x_norm, var, stats), var)


# ═════════════════════════════════════════════════════════════════════════════
# Metric helpers
# ═════════════════════════════════════════════════════════════════════════════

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


def variogram_at(field: np.ndarray, lag: int) -> float:
    dh = field[:, lag:] - field[:, :-lag]
    dv = field[lag:, :] - field[:-lag, :]
    return float(0.5 * np.mean(np.concatenate([dh.ravel(), dv.ravel()]) ** 2))


def hf_power_deficit(psd_true, psd_pred, wavenumbers, scale):
    k_nyq = FIELD_SIZE / (2 * scale)
    mask = wavenumbers > k_nyq
    if mask.sum() == 0:
        return np.nan
    return float(np.sum(psd_pred[mask]) / (np.sum(psd_true[mask]) + 1e-30))


def kl_divergence(y_true, y_pred, n_bins=50):
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    if hi <= lo:
        hi = lo + 1.0
    bins = np.linspace(lo, hi, n_bins + 1)
    p, _ = np.histogram(y_true, bins=bins, density=True)
    q, _ = np.histogram(y_pred, bins=bins, density=True)
    p = p + 1e-10; q = q + 1e-10
    p /= p.sum();  q /= q.sum()
    return float(max(0.0, np.sum(p * np.log(p / q))))


def compute_empirical_cdf(values, n_points=500):
    sv = np.sort(values)
    idx = np.linspace(0, len(sv) - 1, n_points).astype(int)
    return sv[idx], idx / (len(sv) - 1)


# ═════════════════════════════════════════════════════════════════════════════
# Data collection
# ═════════════════════════════════════════════════════════════════════════════

def collect_all(n_samples: int = 200) -> dict:
    import torch
    from torch.utils.data import DataLoader, Subset

    stats = _load_stats()
    rng = np.random.RandomState(42)
    rows: list[dict] = []
    psd_store: dict = {}
    vario_store: dict = {}
    cdf_store: dict = {}
    condvar_store: dict = {}

    combos = [(v, sc, sp) for v in VARS for sc in SCALES for sp in SPLITS]
    pbar = tqdm(combos, desc="Evaluating")
    for var, scale, split in pbar:
        pbar.set_postfix_str(f"{var}/{scale}x/{split}")

        ds = AORCDataset(str(PROCESSED_DIR), split, [var], scale,
                         mode="full", augment=False)
        n_total = len(ds)
        n_use = min(n_samples, n_total)
        idx = (rng.choice(n_total, n_use, replace=False)
               if n_use < n_total else np.arange(n_total))
        loader = DataLoader(Subset(ds, idx), batch_size=1, shuffle=False,
                            num_workers=0, pin_memory=False)

        t1 = {"rmse": [], "mae": [], "kl": [], "ssim": []}
        psd_t_acc, psd_p_acc, n_acc = None, None, 0
        vt_acc = np.zeros(len(VARIOGRAM_LAGS))
        vp_acc = np.zeros(len(VARIOGRAM_LAGS))
        res_y, res_yh = [], []
        RES_MAX = 100_000

        for batch_raw in loader:
            batch = batch_raw[var]
            y  = _denorm_display(batch["y"].squeeze().numpy(), var, stats)
            yh = _denorm_display(batch["y_hat"].squeeze().numpy(), var, stats)
            valid = ~np.isnan(y)
            if valid.sum() < 100:
                continue

            diff = yh[valid] - y[valid]
            t1["rmse"].append(float(np.sqrt(np.mean(diff ** 2))))
            t1["mae"].append(float(np.mean(np.abs(diff))))
            t1["kl"].append(kl_divergence(y[valid].ravel(), yh[valid].ravel()))

            ymin, ymax = float(y[valid].min()), float(y[valid].max())
            dr = ymax - ymin if ymax > ymin else 1.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ws = min(11, min(y.shape) - (1 if min(y.shape) % 2 == 0 else 0))
                if ws < 3:
                    ws = 3
                t1["ssim"].append(float(ssim_fn(
                    (y - ymin) / dr, (yh - ymin) / dr,
                    win_size=ws, data_range=1.0)))

            y_f  = np.where(valid, y,  np.nanmean(y))
            yh_f = np.where(valid, yh, np.nanmean(yh))
            pt = radial_psd(y_f);  pp = radial_psd(yh_f)
            n = min(len(pt), len(pp))
            if psd_t_acc is None:
                psd_t_acc = np.zeros(n)
                psd_p_acc = np.zeros(n)
            psd_t_acc[:n] += pt[:n]
            psd_p_acc[:n] += pp[:n]
            n_acc += 1

            for li, lag in enumerate(VARIOGRAM_LAGS):
                vt_acc[li] += variogram_at(y_f, lag)
                vp_acc[li] += variogram_at(yh_f, lag)

            yv = y[valid].ravel();  yhv = yh[valid].ravel()
            pick = min(2000, len(yv))
            ii = rng.choice(len(yv), pick, replace=False)
            res_y.extend(yv[ii].tolist())
            res_yh.extend(yhv[ii].tolist())
            if len(res_y) > RES_MAX:
                keep = rng.choice(len(res_y), RES_MAX, replace=False)
                res_y  = [res_y[k] for k in keep]
                res_yh = [res_yh[k] for k in keep]

        if not t1["rmse"]:
            continue

        row = {
            "variable": var, "split": split, "scale": scale,
            "rmse_mean": np.mean(t1["rmse"]), "rmse_std": np.std(t1["rmse"]),
            "mae_mean":  np.mean(t1["mae"]),  "mae_std":  np.std(t1["mae"]),
            "kl_mean":   np.mean(t1["kl"]),   "kl_std":   np.std(t1["kl"]),
            "ssim_mean": np.mean(t1["ssim"]), "ssim_std": np.std(t1["ssim"]),
        }
        rows.append(row)

        if n_acc > 0:
            psd_store[(var, split, scale)] = (psd_t_acc / n_acc, psd_p_acc / n_acc)
            vario_store[(var, split, scale)] = (vt_acc / n_acc, vp_acc / n_acc)

        if split == "test_ood":
            ya, yha = np.array(res_y), np.array(res_yh)
            if len(ya) > 100:
                xt, pt_ = compute_empirical_cdf(ya)
                xp, pp_ = compute_empirical_cdf(yha)
                cdf_store[(var, scale)] = (xt, pt_, xp, pp_)

        condvar_store[(var, split, scale)] = _condvar(
            np.array(res_y), np.array(res_yh), n_bins=25)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "bicubic_metrics.csv", index=False)
    log.info("Saved bicubic_metrics.csv (%d rows)", len(df))
    return {"df": df, "psd": psd_store, "vario": vario_store,
            "cdf_ood": cdf_store, "condvar": condvar_store}


def _condvar(y_arr, yh_arr, n_bins=25):
    if len(y_arr) < n_bins * 10:
        return {"bc": [], "sy": [], "syh": [], "cb": []}
    edges = np.unique(np.quantile(y_arr, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return {"bc": [], "sy": [], "syh": [], "cb": []}
    bi = np.clip(np.digitize(y_arr, edges) - 1, 0, len(edges) - 2)
    bc, sy, syh, cb = [], [], [], []
    for b in range(len(edges) - 1):
        sel = bi == b
        if sel.sum() < 5:
            continue
        bc.append(float(np.mean(y_arr[sel])))
        sy.append(float(np.std(y_arr[sel])))
        syh.append(float(np.std(yh_arr[sel])))
        cb.append(float(np.mean(yh_arr[sel] - y_arr[sel])))
    return {"bc": bc, "sy": sy, "syh": syh, "cb": cb}


# ═════════════════════════════════════════════════════════════════════════════
# Figure 1 — Relative RMSE degradation
# ═════════════════════════════════════════════════════════════════════════════

def fig1_relative_rmse(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True,
                             constrained_layout=True)
    fig.suptitle("Relative RMSE degradation (bicubic)")
    fig.text(0.5, 0.93, "Normalised to 2\u00d7 bicubic RMSE = 1.0 for each variable",
             ha="center", fontsize=10, color="grey")
    xticks = list(range(len(SCALES)))
    for col, split in enumerate(SPLITS):
        ax = axes[col]
        for var in VARS:
            sub = df[(df["variable"] == var) & (df["split"] == split)].sort_values("scale")
            if sub.empty:
                continue
            rmses = sub["rmse_mean"].values
            base = rmses[0] if rmses[0] > 0 else 1.0
            ax.plot(xticks[:len(rmses)], rmses / base, "-",
                    marker=VMARKERS[var], color=VCOLORS[var], markersize=6,
                    label=VLABELS[var])
        ax.axhline(1.0, color="grey", ls="--", lw=0.8)
        ax.set_xticks(xticks); ax.set_xticklabels(SCALE_LABELS)
        ax.set_xlabel("Downscaling factor")
        ax.set_title(SLABELS[split])
        ax.grid(alpha=0.3, ls="--")
        if col == 0:
            ax.set_ylabel("Relative RMSE (2\u00d7 = 1.0)")
            ax.legend(loc="upper left")
    return _save(fig, FIG_DIR / "fig1_relative_rmse.png")


# ═════════════════════════════════════════════════════════════════════════════
# Figures 2–4 — Pixel-wise metrics per variable (RMSE, MAE, KL, SSIM)
# ═════════════════════════════════════════════════════════════════════════════

def fig2_4_pixelwise(df: pd.DataFrame) -> list[plt.Figure]:
    figs = []
    fignum = {"precip": 2, "humidity": 3, "temp": 4}
    for var in VARS:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
        fig.suptitle(f"Pixel-wise metrics \u2014 {VLABELS[var]} (bicubic)")
        u = VUNITS[var]
        metrics = [
            ("rmse", f"RMSE ({u})"),
            ("mae",  f"MAE ({u})"),
            ("kl",   "KL divergence (nats)"),
            ("ssim", "SSIM"),
        ]
        xticks = list(range(len(SCALES)))
        for ax, (key, ylabel) in zip(axes.flat, metrics):
            for split in SPLITS:
                sub = df[(df["variable"] == var) & (df["split"] == split)].sort_values("scale")
                if sub.empty:
                    continue
                means = sub[f"{key}_mean"].values
                stds  = sub[f"{key}_std"].values
                c = SCOLORS[split]
                ax.plot(xticks[:len(means)], means, "-o", color=c,
                        markersize=5, label=SLABELS[split])
                ax.fill_between(xticks[:len(means)], means - stds,
                                means + stds, color=c, alpha=0.12)
            ax.set_xticks(xticks); ax.set_xticklabels(SCALE_LABELS)
            ax.set_xlabel("Downscaling factor")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3, ls="--")
            if key == "ssim":
                if var == "precip":
                    ax.set_ylim(0.94, 1.01)
                else:
                    ax.set_ylim(0.5, 1.0)
            if key == "rmse":
                ax.legend()
        figs.append(_save(fig, FIG_DIR / f"fig{fignum[var]}_pixelwise_{var}.png"))
    return figs


# ═════════════════════════════════════════════════════════════════════════════
# Figure 5 — Variogram (3×3, scales 4/8/32 only)
# ═════════════════════════════════════════════════════════════════════════════

def fig5_variogram(vario_store: dict) -> plt.Figure:
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    fig.suptitle("Variogram \u2014 Bicubic baseline")

    for ri, var in enumerate(VARS):
        for ci, split in enumerate(SPLITS):
            ax = axes[ri, ci]
            ymax_local = 0
            for sc in VARIO_SCALES:
                key = (var, split, sc)
                if key not in vario_store:
                    continue
                vt, vp = vario_store[key]
                c = VARIO_COLORS[sc]
                ax.plot(VARIOGRAM_LAGS, vt, "-", color=c, lw=1.5)
                ax.plot(VARIOGRAM_LAGS, vp, "--s", color=c, markersize=4)
                ymax_local = max(ymax_local, max(vt.max(), vp.max()))
            ax.set_xscale("log", base=2)
            ax.grid(alpha=0.3, ls="--")
            if ri == 0:
                ax.set_title(SLABELS[split])
            if ci == 0:
                ax.set_ylabel(f"{VLABELS[var]}\nVariogram ({VUNITS[var]}$^2$)")
            if ri == 2:
                ax.set_xlabel("Lag (pixels)")
            if ymax_local > 0:
                ax.annotate("\u2190 more smoothing", fontsize=8, color="grey",
                            xy=(32, ymax_local * 0.2), ha="center")

    handles = []
    labels  = []
    for sc in VARIO_SCALES:
        sl = f"{sc}\u00d7"
        h1, = axes[0, 0].plot([], [], "-", color=VARIO_COLORS[sc], lw=1.5)
        h2, = axes[0, 0].plot([], [], "--s", color=VARIO_COLORS[sc], markersize=3)
        handles.extend([h1, h2])
        labels.extend([f"{sl} true", f"{sl} pred"])
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), fontsize=11,
               columnspacing=1.5)
    return _save(fig, FIG_DIR / "fig5_variogram.png")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 6 — High-frequency power deficit
# ═════════════════════════════════════════════════════════════════════════════

def fig6_hf_deficit(psd_store: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=True,
                             constrained_layout=True)
    fig.suptitle("High-frequency power deficit (bicubic)")
    xticks = list(range(len(SCALES)))
    for col, var in enumerate(VARS):
        ax = axes[col]
        for split in SPLITS:
            vals = []
            for sc in SCALES:
                key = (var, split, sc)
                if key not in psd_store:
                    vals.append(np.nan); continue
                pt, pp = psd_store[key]
                wn = np.arange(len(pt), dtype=float)
                vals.append(hf_power_deficit(pt, pp, wn, sc))
            c = SCOLORS[split]
            ax.plot(xticks, vals, "-o", color=c, markersize=5,
                    label=SLABELS[split])
            if split == "test_temporal":
                ax.fill_between(xticks, vals, 1.0, color=c, alpha=0.08)
        ax.axhline(1.0, color="grey", ls="--", lw=0.8)
        ax.axhline(0.0, color="grey", ls="--", lw=0.5)
        if col == 2:
            ax.text(xticks[-1], 1.02, "Perfect (ratio = 1)", fontsize=8,
                    color="grey", ha="right")
            ax.text(xticks[-1], 0.03, "No HF power", fontsize=8,
                    color="grey", ha="right")
        ax.set_xticks(xticks); ax.set_xticklabels(SCALE_LABELS)
        ax.set_xlabel("Downscaling factor")
        ax.set_title(VLABELS[var])
        ax.set_ylim(-0.05, 1.08)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(alpha=0.3, ls="--")
        if col == 0:
            ax.set_ylabel("High-freq. power ratio (above Nyquist)")
            ax.legend()
    return _save(fig, FIG_DIR / "fig6_hf_power_deficit.png")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 7 — CDF / CCDF (OOD split)
# ═════════════════════════════════════════════════════════════════════════════

def fig7_cdf_ood(cdf_store: dict) -> plt.Figure:
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), constrained_layout=True)
    fig.suptitle("Distribution comparison \u2014 OOD split (bicubic)")

    for ri, var in enumerate(VARS):
        ax = axes[ri]

        key_2x = (var, 2)
        true_x = cdf_store[key_2x][0] if key_2x in cdf_store else None

        if var == "precip":
            if true_x is not None:
                _, pt_ = compute_empirical_cdf(
                    cdf_store[key_2x][0])
                ccdf_t = 1 - pt_
                mask_t = ccdf_t > 1e-4
                ax.semilogy(true_x[mask_t], ccdf_t[mask_t], "-", color="black",
                            lw=3, zorder=10, label="True")
            for sc in SCALES:
                key = (var, sc)
                if key not in cdf_store:
                    continue
                xp, _, _, pp_ = cdf_store[key]
                ccdf_p = 1 - pp_
                mask_p = ccdf_p > 1e-4
                ax.semilogy(xp[mask_p], ccdf_p[mask_p], "--",
                            color=SCALE_COLORS[sc], lw=1.5, alpha=0.8)
            xmax = np.percentile(true_x, 99.5) if true_x is not None else 30
            ax.set_xlim(0, max(xmax, 5))
            ax.set_xlabel(f"{VLABELS[var]} ({VUNITS[var]})")
            ax.set_ylabel("Exceedance probability P(precip > x)")
            ax.set_title(f"{VLABELS[var]} (CCDF)")
        else:
            if true_x is not None:
                xt, pt_ = compute_empirical_cdf(true_x)
                ax.plot(xt, pt_, "-", color="black", lw=3, zorder=10,
                        label="True")
            for sc in SCALES:
                key = (var, sc)
                if key not in cdf_store:
                    continue
                _, _, xp, pp_ = cdf_store[key]
                ax.plot(xp, pp_, "--", color=SCALE_COLORS[sc], lw=1.5,
                        alpha=0.8)
            ax.set_xlabel(f"{VLABELS[var]} ({VUNITS[var]})")
            ax.set_ylabel("Cumulative probability")
            ax.set_title(f"{VLABELS[var]} (CDF)")
        ax.grid(alpha=0.3, ls="--")

    h_true = plt.Line2D([], [], color="black", ls="-", lw=3, label="True")
    hs = [plt.Line2D([], [], color=SCALE_COLORS[s], ls="--", lw=1.5)
          for s in SCALES]
    fig.legend([h_true] + hs,
               ["True"] + [f"{s}\u00d7 predicted" for s in SCALES],
               loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.03),
               fontsize=11)
    return _save(fig, FIG_DIR / "fig7_cdf_ood.png")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 8 — Conditional variance (temp / temporal)
# ═════════════════════════════════════════════════════════════════════════════

def fig8_condvar(condvar_store: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 5, figsize=(18, 5), constrained_layout=True)
    fig.suptitle("Conditional variance \u2014 Temperature / Temporal (bicubic)")
    fig.text(0.5, 0.92,
             "Blue: true spatial variability | "
             "Orange: bicubic variability | "
             "Grey dashed: mean prediction error (right axis)",
             ha="center", fontsize=9, color="grey")

    for si, sc in enumerate(SCALES):
        ax = axes[si]
        cv = condvar_store.get(("temp", "test_temporal", sc))
        if cv is None or not cv["bc"]:
            ax.set_title(f"{sc}\u00d7 (no data)"); continue

        bc  = np.array(cv["bc"])
        sy  = np.array(cv["sy"])
        syh = np.array(cv["syh"])
        cb  = np.array(cv["cb"])

        ymax = max(np.max(sy), np.max(syh)) * 1.5
        ax.plot(bc, sy, "-o", color="#0077BB", markersize=4,
                label=r"$\sigma(y)$")
        ax.plot(bc, syh, "-o", color="#EE7733", markersize=4,
                label=r"$\sigma(\hat{y})$")
        ax.fill_between(bc, np.maximum(sy * 0.85, 0), sy * 1.15,
                        color="#0077BB", alpha=0.15)

        over = syh > sy
        if over.any() and sc >= 16:
            ax.fill_between(bc, sy, syh, where=over,
                            color="#CC3311", alpha=0.15)
            idx_over = np.where(over)[0]
            if len(idx_over) > 0:
                mid = idx_over[len(idx_over) // 2]
                ax.annotate("Bicubic\nover-disperses", fontsize=8,
                            color="darkred", xy=(bc[mid], syh[mid]),
                            xytext=(bc[mid] - 3, syh[mid] + ymax * 0.15),
                            arrowprops=dict(arrowstyle="->", color="darkred",
                                            lw=0.8),
                            ha="center")

        ax.axhline(0, color="grey", lw=0.4)
        ax.set_ylim(0, ymax)
        ax.set_title(f"{sc}\u00d7")
        ax.grid(alpha=0.3, ls="--")

        c_ticks = [5, 10, 15, 20, 25, 30, 35, 40]
        ax.set_xticks([t for t in c_ticks if bc.min() - 2 <= t <= bc.max() + 2])
        if si == 2:
            ax.set_xlabel(f"Temperature ({VUNITS['temp']})")
        if si == 0:
            ax.set_ylabel(f"Conditional std ({VUNITS['temp']})")
            ax.legend(fontsize=10, loc="upper left")

        ax2 = ax.twinx()
        ax2.plot(bc, cb, "--", color="grey", alpha=0.7)
        ax2.axhline(0, color="grey", lw=0.5, alpha=0.5)
        ax2.tick_params(axis="y", labelcolor="grey")
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color("grey")
        if si == 4:
            ax2.set_ylabel(f"Cond. bias ({VUNITS['temp']})", color="grey")

    return _save(fig, FIG_DIR / "fig8_condvar_temp_temporal.png")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 9 — Sample inspection grid (3×5)
# ═════════════════════════════════════════════════════════════════════════════

def fig9_sample_inspection() -> plt.Figure:
    stats = _load_stats()
    fig, axes = plt.subplots(3, 5, figsize=(20, 15), constrained_layout=True)
    fig.suptitle("Bicubic baseline \u2014 sample output (OOD split)")

    sample_idx = {}
    ds_first = AORCDataset(str(PROCESSED_DIR), "test_ood", ["precip"], 2,
                           mode="full", augment=False)
    best_mean, best_i = -1, 0
    for i in range(min(50, len(ds_first))):
        y_n = ds_first[i]["precip"]["y"].squeeze().numpy()
        y_p = to_display_units(_denorm(y_n, "precip", stats), "precip")
        m = float(np.nanmean(y_p))
        if m > best_mean:
            best_mean = m; best_i = i
    sample_idx["precip"] = best_i
    sample_idx["humidity"] = 0
    sample_idx["temp"] = 0
    log.info("  precip sample idx=%d (mean=%.2f mm)", best_i, best_mean)

    for ri, var in enumerate(VARS):
        vmin_row, vmax_row = None, None
        fields = []
        for ci, sc in enumerate(SCALES):
            ds = AORCDataset(str(PROCESSED_DIR), "test_ood", [var], sc,
                             mode="full", augment=False)
            batch = ds[sample_idx[var]][var]
            yh_n = batch["y_hat"].squeeze().numpy()
            yh = to_display_units(_denorm(yh_n, var, stats), var)
            fields.append(yh)
            if ci == 0:
                vmin_row = float(np.nanmin(yh))
                vmax_row = float(np.nanmax(yh))

        for ci, (sc, yh) in enumerate(zip(SCALES, fields)):
            ax = axes[ri, ci]
            im = ax.imshow(yh, origin="upper", cmap=VCMAPS[var],
                           vmin=vmin_row, vmax=vmax_row)
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(f"{sc}\u00d7 bicubic")
            if ci == 0:
                ax.set_ylabel(VLABELS[var], fontsize=13)
            cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
            cb.set_label(VUNITS[var], fontsize=10)

    fig.text(0.5, -0.01,
             "Each row uses the same timestep. Precipitation sample "
             "selected for non-zero rainfall. Colour scale fixed within each row.",
             ha="center", fontsize=10, color="grey")
    return _save(fig, FIG_DIR / "fig9_sample_inspection.png")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Generate 9 baseline figures")
    parser.add_argument("--n-samples", type=int, default=200, dest="n_samples")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    _apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Collecting metrics (n_samples=%d) ...", args.n_samples)
    data = collect_all(n_samples=args.n_samples)
    df = data["df"]

    log.info("Generating figures ...")
    all_figs: list[plt.Figure] = []
    all_figs.append(fig1_relative_rmse(df))
    all_figs.extend(fig2_4_pixelwise(df))
    all_figs.append(fig5_variogram(data["vario"]))
    all_figs.append(fig6_hf_deficit(data["psd"]))
    all_figs.append(fig7_cdf_ood(data["cdf_ood"]))
    all_figs.append(fig8_condvar(data["condvar"]))
    all_figs.append(fig9_sample_inspection())

    pdf_path = FIG_DIR / "bicubic_baseline_all_figures.pdf"
    try:
        with PdfPages(pdf_path) as pdf:
            for f in all_figs:
                pdf.savefig(f, dpi=300, bbox_inches="tight")
        log.info("Saved combined PDF: %s", pdf_path.name)
    except PermissionError:
        log.warning("Could not write %s \u2014 close it in any viewer first.",
                    pdf_path.name)

    for f in all_figs:
        plt.close(f)
    log.info("Done. %d figures in %s", len(all_figs), FIG_DIR)


if __name__ == "__main__":
    main()
