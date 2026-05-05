import os
#!/usr/bin/env python3
"""
SDRI above bicubic baseline – U-Net vs Diffusion on test_OOD.

2×2 figure (matching recoverability_metrics.py style):
  panels → 4 SDRI metrics  (Variance, Distribution, Structure, Extreme)
  color  → variable        (Temperature=tab:blue, Precipitation=tab:orange, Humidity=tab:green)
  marker → variable        (o, s, ^)
  line   → model           (solid=U-Net, dashed=Diffusion)
X-axis  → bicubic SDRI value per scale (actual float values, range 0–1)
Y-axis  → model_SDRI − bicubic_SDRI  (performance above baseline)

Uses the exact same metric functions as recoverability_metrics.py.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

SCRIPTS = Path(__file__).resolve().parent)
sys.path.insert(0, str(SCRIPTS))

from recoverability_metrics import (
    variance_recoverability_from_arrays,
    distribution_recoverability_from_arrays,
    variogram_recoverability_from_arrays,
    extreme_recoverability_from_arrays,
)

# ── paths ─────────────────────────────────────────────────────────────────
REPO   = Path(os.environ.get("AORC_BASE", str(Path(__file__).resolve().parent.parent))))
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

# Metric params identical to recoverability_metrics.py defaults
JS_BINS     = 512
VARIO_BINS  = 20
VARIO_PAIRS = 2000
Q_HI, Q_LO = 0.99, 0.01

# Visual style matching recoverability_metrics.py
COLORS  = {"Temperature": "tab:blue", "Precipitation": "tab:orange", "Humidity": "tab:green"}
MARKERS = {"Temperature": "o", "Precipitation": "s", "Humidity": "^"}
MDL_LS  = {"unet": "-", "diffusion": "--"}


# ── helpers ───────────────────────────────────────────────────────────────
def load_npy(path: Path, stochastic: bool = False) -> np.ndarray:
    arr = np.load(path, mmap_mode="r")
    if stochastic and arr.ndim == 4:
        arr = arr[0]          # first ensemble member → (N, H, W)
    return np.asarray(arr, dtype=np.float32)


def compute_all_sdri(
    y: np.ndarray,
    x_by_scale: dict[int, np.ndarray],
    var_name: str,
    rng: np.random.Generator,
) -> dict[str, dict[int, float]]:
    """Compute all 4 SDRI metrics using the exact same functions as recoverability_metrics.py."""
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

results: dict = {}   # results[var_short]["bicubic" | model_key][metric][scale]

for var_name, var_short in VARS:
    print(f"\n{'='*50}\n{var_name}\n{'='*50}", flush=True)
    rng = np.random.default_rng(VAR_SEED[var_short])

    y = load_npy(REF / "targets" / f"{var_short}.npy")
    results[var_short] = {}

    bic_by_scale = {
        s: load_npy(REF / "bicubic" / var_short / f"{s}x.npy")
        for s in SCALES
    }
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
    ("variance",     "A) SDRI Variance",      "Variance recoverability above bicubic"),
    ("distribution", "B) SDRI Distribution",  "Distributional recoverability above bicubic"),
    ("structure",    "C) SDRI Structure",      "Structural recoverability above bicubic"),
    ("extreme",      "D) SDRI Extreme",        "Extreme recoverability above bicubic"),
]

fs = 20
plt.rcParams.update({
    "font.size":        fs,
    "axes.titlesize":   fs + 2,
    "axes.labelsize":   fs,
    "xtick.labelsize":  fs - 1,
    "ytick.labelsize":  fs - 1,
    "legend.fontsize":  fs - 1,
})

panel_pos = [(0, 0), (0, 1), (1, 0), (1, 1)]
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle(
    "Performance above bicubic baseline – test OOD",
    fontsize=fs + 2, fontweight="bold",
)

for (row, col), (metric_key, panel_title, ylabel) in zip(panel_pos, METRIC_KEYS):
    ax = axes[row, col]
    ax.set_axisbelow(True)
    ax.axhline(0.0, color="grey", ls="--", lw=2.5, alpha=0.8, zorder=1)
    ax.set_title(f"{panel_title}\n{ylabel}", loc="left", fontweight="bold")
    ax.set_ylabel("Δ SDRI (model − bicubic)")
    ax.set_xlabel("Bicubic SDRI")
    ax.grid(True, alpha=0.3)

    for var_name, var_short in VARS:
        bic_sdri = results[var_short]["bicubic"][metric_key]
        x_vals = [bic_sdri[s] for s in SCALES]

        for mdl_key in MODELS:
            if mdl_key not in results[var_short]:
                continue
            if metric_key not in results[var_short][mdl_key]:
                continue
            mdl_sdri = results[var_short][mdl_key][metric_key]
            y_delta = [mdl_sdri.get(s, np.nan) - bic_sdri[s] for s in SCALES]
            ax.plot(
                x_vals, y_delta,
                color=COLORS[var_name],
                marker=MARKERS[var_name],
                ls=MDL_LS[mdl_key],
                linewidth=3.0,
                markersize=11,
                alpha=0.88,
                zorder=2,
            )

    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", which="major", labelsize=fs - 1)

# ── shared legend ─────────────────────────────────────────────────────────
# variable colour/marker entries
var_handles = [
    Line2D([0], [0], color=COLORS[v], marker=MARKERS[v],
           linewidth=3.0, markersize=11, label=v)
    for v, _ in VARS
]
# model line-style entries (neutral grey so colour isn't double-encoded)
mdl_handles = [
    Line2D([0], [0], color="black", ls=MDL_LS[m], linewidth=3.0,
           label=MODELS[m])
    for m in MODELS
]
ref_handle = Line2D([0], [0], color="grey", ls="--", linewidth=2.5,
                    label="Bicubic baseline (Δ = 0)")

fig.legend(
    handles=var_handles + mdl_handles + [ref_handle],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.01),
    ncol=len(var_handles) + len(mdl_handles) + 1,
    fontsize=fs - 1,
    framealpha=0.9,
    handlelength=2.0,
    columnspacing=1.2,
)

fig.tight_layout(rect=[0, 0.08, 1, 1])

out = OUTDIR / "sdri_above_baseline_ood_unet_diffusion.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved → {out}")
