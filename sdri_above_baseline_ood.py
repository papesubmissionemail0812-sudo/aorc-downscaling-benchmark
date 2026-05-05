#!/usr/bin/env python3
"""
SDRI above bicubic baseline – U-Net vs Diffusion on test_OOD.

4-row × 3-col figure:
  rows  → 4 SDRI metrics  (Variance, Distribution, Structure, Extreme)
  cols  → 3 variables     (Temperature, Precipitation, Humidity)
X-axis  → bicubic SDRI per scale, plotted at evenly-spaced positions (labelled)
Y-axis  → model_SDRI − bicubic_SDRI  (performance above baseline)

Uses the exact same metric functions as recoverability_metrics.py.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from recoverability_metrics import (
    variance_recoverability_from_arrays,
    distribution_recoverability_from_arrays,
    variogram_recoverability_from_arrays,
    extreme_recoverability_from_arrays,
)

# ── paths ─────────────────────────────────────────────────────────────────
REPO   = Path(os.environ.get("AORC_BASE", str(Path(__file__).resolve().parents[1])))
REF    = REPO / "eval_results" / "representative_eval" / "reference" / "test_ood"
PREDS  = REPO / "eval_results" / "representative_eval" / "predictions" / "test_ood"
OUTDIR = REPO / "eval_results" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

# ── config ────────────────────────────────────────────────────────────────
SCALES = [2, 4, 8, 16, 32]

VARS = [
    ("Temperature",  "temp"),
    ("Precipitation", "precip"),
    ("Humidity",      "humidity"),
]
MODELS = {"unet": "U-Net", "diffusion": "Diffusion"}
PRECIP_SINGLE_TAIL = {"Precipitation"}

JS_BINS     = 512
VARIO_BINS  = 20
VARIO_PAIRS = 2000
Q_HI, Q_LO = 0.99, 0.01

MDL_STYLE = {
    "unet":      dict(color="tab:blue", marker="*", ms=11, ls="-",  lw=1.8),
    "diffusion": dict(color="tab:red",  marker="D", ms=7,  ls="--", lw=1.8),
}


# ── helpers ───────────────────────────────────────────────────────────────
def load_npy(path: Path, stochastic: bool = False) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    if stochastic and arr.ndim == 4:
        arr = arr[0]
    return np.asarray(arr, dtype=np.float32)


def compute_all_sdri(
    y: np.ndarray,
    x_by_scale: dict[int, np.ndarray],
    var_name: str,
    rng: np.random.Generator,
) -> dict[str, dict[int, float]]:
    sub_rng = np.random.default_rng(int(rng.integers(0, 2**31)))
    var_d = variance_recoverability_from_arrays(y, x_by_scale, SCALES)
    js_d  = distribution_recoverability_from_arrays(y, x_by_scale, SCALES, n_bins=JS_BINS)
    vario_d, _, _ = variogram_recoverability_from_arrays(
        y, x_by_scale, SCALES, sub_rng,
        n_bins=VARIO_BINS, pairs_per_bin=VARIO_PAIRS,
    )
    hi_d, lo_d = extreme_recoverability_from_arrays(
        y, x_by_scale, SCALES, q_hi=Q_HI, q_lo=Q_LO
    )
    if var_name in PRECIP_SINGLE_TAIL:
        ext_d = {s: hi_d[s] for s in SCALES}
    else:
        ext_d = {s: float(np.mean([hi_d[s], lo_d[s]])) for s in SCALES}

    return {
        "variance":     {s: var_d[s]   for s in SCALES},
        "distribution": {s: js_d[s]    for s in SCALES},
        "structure":    {s: vario_d[s] for s in SCALES if s in vario_d},
        "extreme":      ext_d,
    }


# ── computation ───────────────────────────────────────────────────────────
VAR_SEED = {"temp": 0, "precip": 1, "humidity": 2}
results: dict = {}

for var_name, var_short in VARS:
    print(f"\n{'='*50}\n{var_name}\n{'='*50}", flush=True)
    rng = np.random.default_rng(VAR_SEED[var_short])
    y = load_npy(REF / "targets" / f"{var_short}.npy")
    results[var_short] = {}

    bic_by_scale = {s: load_npy(REF / "bicubic" / var_short / f"{s}x.npy") for s in SCALES}
    results[var_short]["bicubic"] = compute_all_sdri(y, bic_by_scale, var_name, rng)
    print("  bicubic done", flush=True)

    for mdl_key, mdl_label in MODELS.items():
        stoch = mdl_key == "diffusion"
        mdl_by_scale: dict[int, np.ndarray] = {}
        ok = True
        for s in SCALES:
            fp = PREDS / mdl_key / var_short / f"{s}x.npy"
            if not fp.exists():
                print(f"  MISSING: {fp}")
                ok = False
                break
            mdl_by_scale[s] = load_npy(fp, stochastic=stoch)
        if not ok:
            continue
        results[var_short][mdl_key] = compute_all_sdri(y, mdl_by_scale, var_name, rng)
        print(f"  {mdl_label} done", flush=True)

print("\nAll metrics computed. Building figure ...", flush=True)


# ── plotting ──────────────────────────────────────────────────────────────
METRIC_KEYS = [
    ("variance",     "SDRI Variance"),
    ("distribution", "SDRI Distribution"),
    ("structure",    "SDRI Structure"),
    ("extreme",      "SDRI Extreme"),
]

fs = 20
plt.rcParams.update({
    "font.size":        fs,
    "axes.titlesize":   fs,
    "axes.labelsize":   fs,
    "xtick.labelsize":  fs - 1,
    "ytick.labelsize":  fs - 1,
    "legend.fontsize":  fs - 1,
})

x_pos = np.arange(len(SCALES), dtype=float)

fig, axes = plt.subplots(4, 3, figsize=(20, 22))
fig.suptitle(
    "Performance above bicubic baseline – test OOD\n(U-Net vs Diffusion)",
    fontsize=fs + 2, fontweight="bold",
)

for row, (metric_key, metric_title) in enumerate(METRIC_KEYS):
    for col, (var_name, var_short) in enumerate(VARS):
        ax = axes[row, col]
        ax.set_axisbelow(True)

        bic_sdri = results[var_short]["bicubic"][metric_key]
        bic_vals = [bic_sdri[s] for s in SCALES]

        ax.axhline(0.0, color="grey", ls="--", lw=2.0, alpha=0.7, zorder=1)

        for mdl_key, mdl_label in MODELS.items():
            if mdl_key not in results[var_short]:
                continue
            if metric_key not in results[var_short][mdl_key]:
                continue
            mdl_sdri = results[var_short][mdl_key][metric_key]
            y_delta = [mdl_sdri.get(s, np.nan) - bic_sdri[s] for s in SCALES]
            st = MDL_STYLE[mdl_key]
            ax.plot(
                x_pos, y_delta,
                color=st["color"], marker=st["marker"], markersize=st["ms"],
                ls=st["ls"], lw=st["lw"], alpha=0.88, zorder=2,
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"{v:.3f}" for v in bic_vals], rotation=35, ha="right")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(True, alpha=0.25)

        # Scale labels (2×, 4×, …) along top edge
        for xi, s in zip(x_pos, SCALES):
            ax.annotate(
                f"{s}×", xy=(xi, 1), xycoords=("data", "axes fraction"),
                ha="center", va="bottom", fontsize=fs - 4, color="dimgrey",
                xytext=(0, 3), textcoords="offset points",
            )

        if col == 0:
            ax.set_ylabel(f"{metric_title}\nΔ SDRI", fontsize=fs - 1)
        if row == 0:
            ax.set_title(var_name, fontsize=fs, fontweight="bold")
        if row == len(METRIC_KEYS) - 1:
            ax.set_xlabel("Bicubic SDRI", fontsize=fs - 1)

        ax.tick_params(axis="both", which="major", labelsize=fs - 1)

# shared legend
legend_handles = [
    Line2D([0], [0],
           color=MDL_STYLE[m]["color"], marker=MDL_STYLE[m]["marker"],
           markersize=MDL_STYLE[m]["ms"], ls=MDL_STYLE[m]["ls"],
           lw=MDL_STYLE[m]["lw"], label=MODELS[m])
    for m in MODELS
] + [
    Line2D([0], [0], color="grey", ls="--", lw=2.0, label="Bicubic baseline (Δ = 0)")
]
fig.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.01),
    ncol=3, fontsize=fs - 1, framealpha=0.9,
    handlelength=2.0, columnspacing=1.5,
)

fig.tight_layout(rect=[0, 0.04, 1, 1])

out = OUTDIR / "sdri_above_baseline_ood_unet_diffusion_4x3.png"
fig.savefig(out, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved → {out}")
