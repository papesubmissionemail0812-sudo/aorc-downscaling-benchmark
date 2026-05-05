import os
#!/usr/bin/env python3
"""
Reload SDRI results from JSON cache and replot with per-panel dynamic y-limits.
Linear y-scale so values near 1.0 are not compressed.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

REPO   = Path(os.environ.get("AORC_BASE", str(Path(__file__).resolve().parent.parent))))
CACHE  = REPO / "eval_results" / "sdri_results.json"
OUTDIR = REPO / "eval_results" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

SCALES    = [2, 4, 8, 16, 32]
TEST_SETS = ["test_spatial", "test_temporal", "test_ood"]
VARS      = ["Temperature", "Precipitation", "Humidity"]
MODELS_ML = ["unet", "cgan", "diffusion", "unet_diffusion"]
ALL_MODELS= ["bicubic"] + MODELS_ML

MDL_COLOR  = {
    "bicubic":        "#888888",
    "unet":           "#1f77b4",
    "cgan":           "#d62728",
    "diffusion":      "#9467bd",
    "unet_diffusion": "#2ca02c",
}
MDL_LS     = {"bicubic":"--","unet":"-","cgan":"-","diffusion":"-","unet_diffusion":"-"}
MDL_MARKER = {"bicubic":"X","unet":"*","cgan":"o","diffusion":"D","unet_diffusion":"s"}
MDL_MS     = {"bicubic":8,"unet":10,"cgan":7,"diffusion":7,"unet_diffusion":7}
MDL_LABEL  = {"bicubic":"Bicubic","unet":"U-Net","cgan":"cGAN",
              "diffusion":"Diffusion","unet_diffusion":"Hybrid"}

METRICS = [
    ("variance",     "A) SDRI Variance"),
    ("distribution", "B) SDRI Distribution"),
    ("structure",    "C) SDRI Structure"),
    ("extreme",      "D) SDRI Extreme"),
]
TEST_TITLES = {
    "test_spatial":  "Spatial generalisation — NE region",
    "test_temporal": "Temporal generalisation — SW region (training region)",
    "test_ood":      "Spatio-temporal OOD — NE region, held-out year",
}
COL_BG = {"Temperature":"#eaf2fb","Precipitation":"#fef9e7","Humidity":"#eafaf1"}

# ── load cache ────────────────────────────────────────────────────────────────
print(f"Loading {CACHE} ...")
with open(CACHE) as f:
    raw = json.load(f)

def _int_keys(d):
    if not isinstance(d, dict): return d
    out = {}
    for k, v in d.items():
        try: k = int(k)
        except (ValueError, TypeError): pass
        out[k] = _int_keys(v)
    return out

results = _int_keys(raw)

# ── plotting ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size":10,"axes.titlesize":10.5,
    "axes.labelsize":9,"xtick.labelsize":8.5,"ytick.labelsize":8.5,
})

for ts in TEST_SETS:
    fig, axes = plt.subplots(
        4, 3, figsize=(13, 13),
        sharex=True, sharey=False,
        gridspec_kw={"hspace":0.42,"wspace":0.32},
    )
    fig.suptitle(TEST_TITLES[ts], fontsize=13, fontweight="bold", y=1.01)

    for ri, (metric_key, panel_title) in enumerate(METRICS):
        for ci, var in enumerate(VARS):
            ax = axes[ri, ci]
            ax.set_facecolor(COL_BG[var])

            if ri == 0:
                ax.set_title(var, fontsize=10.5, fontweight="bold", pad=5)
            if ci == 0:
                ax.set_ylabel(panel_title, fontsize=9)
            if ri == len(METRICS)-1:
                ax.set_xlabel("Scaling factor", fontsize=9)

            # row label on right
            if ci == 2:
                twin = ax.twinx()
                twin.set_ylabel(panel_title, fontsize=9, fontweight="bold",
                                rotation=270, labelpad=14, va="bottom")
                twin.set_yticks([])
                twin.spines[["top","right","bottom","left"]].set_visible(False)

            ax.set_xscale("log", base=2)
            ax.set_xticks(SCALES)
            ax.set_xticklabels([str(s) for s in SCALES])
            ax.xaxis.set_minor_locator(mticker.NullLocator())
            ax.grid(True, alpha=0.25)

            # ── collect all values for this panel to set y-limits ────────────
            all_vals = []
            var_data = results.get(ts, {}).get(var, {})
            series = {}   # model → (xs, ys)
            for model in ALL_MODELS:
                mdata = var_data.get(model, {})
                xs, ys = [], []
                for s in SCALES:
                    if s in mdata and metric_key in mdata[s]:
                        v = mdata[s][metric_key]
                        xs.append(s); ys.append(v)
                        all_vals.append(v)
                series[model] = (xs, ys)

            # dynamic y-limits with 20 % padding of the data range
            if all_vals:
                lo, hi = min(all_vals), max(all_vals)
                span = hi - lo if hi > lo else 0.05
                pad  = max(span * 0.25, 0.01)
                ylo  = max(0.0,  lo - pad)
                yhi  = min(1.05, hi + pad)
                # ensure at least a minimum visible window
                if yhi - ylo < 0.04:
                    mid = (ylo + yhi) / 2
                    ylo, yhi = max(0.0, mid - 0.02), min(1.05, mid + 0.02)
                ax.set_ylim(ylo, yhi)
            else:
                ax.set_ylim(0.0, 1.05)

            ax.axhline(1.0, color="grey", ls=":", lw=0.8, alpha=0.6, zorder=0)

            # ── draw lines ───────────────────────────────────────────────────
            for model in ALL_MODELS:
                xs, ys = series[model]
                if xs:
                    ax.plot(xs, ys,
                            color=MDL_COLOR[model],
                            ls=MDL_LS[model],
                            marker=MDL_MARKER[model],
                            ms=MDL_MS[model], lw=1.7, alpha=0.9,
                            zorder=3 if model != "bicubic" else 2)

    # ── legend ────────────────────────────────────────────────────────────────
    handles = [
        Line2D([0],[0], color=MDL_COLOR[m], ls=MDL_LS[m],
               marker=MDL_MARKER[m], ms=MDL_MS[m], lw=1.7, label=MDL_LABEL[m])
        for m in ALL_MODELS
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.03), ncol=len(ALL_MODELS),
               fontsize=10, framealpha=0.9, handlelength=2.2, columnspacing=1.5)

    out = OUTDIR / f"sdri_clean_{ts}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")

print("Done.")
