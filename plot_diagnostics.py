import os
#!/usr/bin/env python3
"""
Diagnostic sanity-check figures.
One figure per test set, 4 rows × 3 cols:
  Row 1: RMSE vs scaling factor
  Row 2: PDF (pixel-value histogram) at DIAG_SCALE
  Row 3: Variogram γ(h) vs lag at DIAG_SCALE
  Row 4: Q99 (solid) and Q01 (dashed) per-sample mean vs scaling factor
         (Q01 only for Temperature and Humidity)

Ground truth shown as thick black line/histogram in rows 2–4.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

REPO   = Path(os.environ.get("AORC_BASE", str(Path(__file__).resolve().parent.parent))))
EVAL   = REPO / "eval_results" / "representative_eval"
PREDS  = EVAL / "predictions"
REF    = EVAL / "reference"
OUTDIR = REPO / "eval_results" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

SCALES     = [2, 4, 8, 16, 32]
DIAG_SCALE = 16                # scale used for PDF / variogram panels
TEST_SETS  = ["test_spatial", "test_temporal", "test_ood"]
VARS       = ["Temperature", "Precipitation", "Humidity"]
VAR_SHORT  = {"Temperature":"temp","Precipitation":"precip","Humidity":"humidity"}
MODELS_ML  = ["unet","cgan","diffusion","unet_diffusion"]
ALL_MODELS = ["bicubic"] + MODELS_ML
SKIP       = {("cgan","Precipitation",8)}

MDL_COLOR = {
    "bicubic":"#888888","unet":"#1f77b4","cgan":"#d62728",
    "diffusion":"#9467bd","unet_diffusion":"#2ca02c",
}
MDL_LS    = {"bicubic":"--","unet":"-","cgan":"-","diffusion":"-","unet_diffusion":"-"}
MDL_MK    = {"bicubic":"X","unet":"*","cgan":"o","diffusion":"D","unet_diffusion":"s"}
MDL_MS    = {"bicubic":7,"unet":9,"cgan":6,"diffusion":6,"unet_diffusion":6}
MDL_LABEL = {"bicubic":"Bicubic","unet":"U-Net","cgan":"cGAN",
             "diffusion":"Diffusion","unet_diffusion":"Hybrid"}

TEST_TITLES = {
    "test_spatial":  "Spatial generalisation — NE region",
    "test_temporal": "Temporal generalisation — SW region (training region)",
    "test_ood":      "Spatio-temporal OOD — NE region, held-out year",
}
COL_BG = {"Temperature":"#eaf2fb","Precipitation":"#fef9e7","Humidity":"#eafaf1"}

# ── helpers ────────────────────────────────────────────────────────────────────

def load_arr(path: Path, stoch=False) -> np.ndarray:
    a = np.load(path, mmap_mode="r")
    if stoch and a.ndim == 4:
        a = a[0]
    return np.asarray(a, dtype=np.float32)


def rmse(y, x):
    return float(np.sqrt(np.mean((y - x)**2)))


def per_sample_quantile(stack, q):
    """Return mean and std of per-sample quantile(q) over N frames."""
    vals = [float(np.quantile(stack[i], q)) for i in range(stack.shape[0])]
    return float(np.mean(vals)), float(np.std(vals))


def pdf_kde(stack, n_pts=300):
    """KDE over pooled pixel values (subsample for speed)."""
    flat = stack.ravel().astype(np.float64)
    # subsample for KDE speed
    if len(flat) > 500_000:
        rng = np.random.default_rng(0)
        flat = rng.choice(flat, size=500_000, replace=False)
    kde = gaussian_kde(flat, bw_method="scott")
    lo, hi = np.percentile(flat, 0.5), np.percentile(flat, 99.5)
    xs = np.linspace(lo, hi, n_pts)
    return xs, kde(xs)


def variogram_mean(stack, n_bins=20, max_pairs=800, seed=42):
    """Mean variogram profile γ(h) over N frames."""
    rng = np.random.default_rng(seed)
    N, H, W = stack.shape
    max_lag = max(H, W) / 2.0
    edges = np.linspace(0, max_lag, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gsum = np.zeros(n_bins); gcnt = np.zeros(n_bins)
    for i in range(N):
        z = stack[i].astype(np.float64)
        for _ in range(10):
            if np.all(gcnt >= max_pairs * N): break
            B = 20_000
            i1=rng.integers(0,H,B); j1=rng.integers(0,W,B)
            i2=rng.integers(0,H,B); j2=rng.integers(0,W,B)
            d=np.hypot(i2-i1, j2-j1); mk=d>0
            b=np.clip(np.searchsorted(edges[1:],d[mk],side="right"),0,n_bins-1)
            hs=0.5*(z[i1[mk],j1[mk]]-z[i2[mk],j2[mk]])**2
            for bi in range(n_bins):
                sel=np.flatnonzero(b==bi)
                if not len(sel): continue
                gsum[bi]+=hs[sel].sum(); gcnt[bi]+=len(sel)
    gm=np.full(n_bins,np.nan); v=gcnt>0; gm[v]=gsum[v]/gcnt[v]
    return centers, gm


# ── main loop ─────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.size":9.5,"axes.titlesize":10,"axes.labelsize":9,
    "xtick.labelsize":8,"ytick.labelsize":8,
})

for ts in TEST_SETS:
    print(f"\n{'='*60}\n{ts}\n{'='*60}")
    fig, axes = plt.subplots(
        4, 3, figsize=(14, 15),
        gridspec_kw={"hspace":0.45,"wspace":0.32},
    )
    fig.suptitle(TEST_TITLES[ts], fontsize=13, fontweight="bold", y=1.01)

    ROW_LABELS = [
        f"RMSE vs scale",
        f"PDF at {DIAG_SCALE}×",
        f"Variogram at {DIAG_SCALE}×",
        "Q99 / Q01 vs scale",
    ]

    for ci, var in enumerate(VARS):
        short = VAR_SHORT[var]
        print(f"  {var} ...", flush=True)

        # load ground truth once
        y = load_arr(REF / ts / "targets" / f"{short}.npy")   # (100,512,512)

        for ri in range(4):
            ax = axes[ri, ci]
            ax.set_facecolor(COL_BG[var])
            if ri == 0: ax.set_title(var, fontsize=11, fontweight="bold", pad=5)
            if ci == 0: ax.set_ylabel(ROW_LABELS[ri], fontsize=9)
            ax.grid(True, alpha=0.22)

        # ── Row 1: RMSE vs scale ─────────────────────────────────────────────
        ax1 = axes[0, ci]
        ax1.set_xscale("log", base=2)
        ax1.set_xticks(SCALES); ax1.set_xticklabels([str(s) for s in SCALES])
        ax1.xaxis.set_minor_locator(mticker.NullLocator())
        ax1.set_xlabel("Scaling factor")

        for model in ALL_MODELS:
            stoch = model in ("diffusion","unet_diffusion")
            xs, ys = [], []
            for s in SCALES:
                if (model, var, s) in SKIP: continue
                if model == "bicubic":
                    fp = REF / ts / "bicubic" / short / f"{s}x.npy"
                else:
                    fp = PREDS / ts / model / short / f"{s}x.npy"
                if not fp.exists(): continue
                x = load_arr(fp, stoch=stoch)
                xs.append(s); ys.append(rmse(y, x))
            if xs:
                ax1.plot(xs, ys, color=MDL_COLOR[model], ls=MDL_LS[model],
                         marker=MDL_MK[model], ms=MDL_MS[model], lw=1.6, alpha=0.9)

        # ── Row 2: PDF at DIAG_SCALE ─────────────────────────────────────────
        ax2 = axes[1, ci]
        ax2.set_xlabel("Normalised pixel value")
        ax2.set_ylabel("Density")

        # ground truth PDF
        gx, gy = pdf_kde(y)
        ax2.fill_between(gx, gy, alpha=0.15, color="black")
        ax2.plot(gx, gy, color="black", lw=2.0, label="Ground truth")

        for model in ALL_MODELS:
            if (model, var, DIAG_SCALE) in SKIP: continue
            stoch = model in ("diffusion","unet_diffusion")
            if model == "bicubic":
                fp = REF / ts / "bicubic" / short / f"{DIAG_SCALE}x.npy"
            else:
                fp = PREDS / ts / model / short / f"{DIAG_SCALE}x.npy"
            if not fp.exists(): continue
            x = load_arr(fp, stoch=stoch)
            px, py = pdf_kde(x)
            ax2.plot(px, py, color=MDL_COLOR[model], ls=MDL_LS[model], lw=1.5, alpha=0.9)

        # ── Row 3: Variogram at DIAG_SCALE ──────────────────────────────────
        ax3 = axes[2, ci]
        ax3.set_xlabel("Lag (pixels)")
        ax3.set_ylabel("Semi-variance γ(h)")
        print(f"    variogram ground truth ...", flush=True)
        lags, gy_vario = variogram_mean(y)
        ax3.plot(lags, gy_vario, color="black", lw=2.5, label="Ground truth")

        for model in ALL_MODELS:
            if (model, var, DIAG_SCALE) in SKIP: continue
            stoch = model in ("diffusion","unet_diffusion")
            if model == "bicubic":
                fp = REF / ts / "bicubic" / short / f"{DIAG_SCALE}x.npy"
            else:
                fp = PREDS / ts / model / short / f"{DIAG_SCALE}x.npy"
            if not fp.exists(): continue
            x = load_arr(fp, stoch=stoch)
            print(f"    variogram {model} ...", flush=True)
            lags_x, gx_vario = variogram_mean(x)
            ax3.plot(lags_x, gx_vario, color=MDL_COLOR[model],
                     ls=MDL_LS[model], lw=1.5, alpha=0.9)

        # ── Row 4: Q99 and Q01 vs scale ──────────────────────────────────────
        ax4 = axes[3, ci]
        ax4.set_xscale("log", base=2)
        ax4.set_xticks(SCALES); ax4.set_xticklabels([str(s) for s in SCALES])
        ax4.xaxis.set_minor_locator(mticker.NullLocator())
        ax4.set_xlabel("Scaling factor")
        ax4.set_ylabel("Quantile value")

        # ground truth Q99/Q01 (constant reference — same y for all scales)
        q99_gt, _ = per_sample_quantile(y, 0.99)
        ax4.axhline(q99_gt, color="black", lw=2.0, ls="-",  alpha=0.7,
                    label="GT Q99")
        if var != "Precipitation":
            q01_gt, _ = per_sample_quantile(y, 0.01)
            ax4.axhline(q01_gt, color="black", lw=2.0, ls="--", alpha=0.7,
                        label="GT Q01")

        for model in ALL_MODELS:
            stoch = model in ("diffusion","unet_diffusion")
            xs99, ys99, xs01, ys01 = [], [], [], []
            for s in SCALES:
                if (model, var, s) in SKIP: continue
                if model == "bicubic":
                    fp = REF / ts / "bicubic" / short / f"{s}x.npy"
                else:
                    fp = PREDS / ts / model / short / f"{s}x.npy"
                if not fp.exists(): continue
                x = load_arr(fp, stoch=stoch)
                m99, _ = per_sample_quantile(x, 0.99)
                xs99.append(s); ys99.append(m99)
                if var != "Precipitation":
                    m01, _ = per_sample_quantile(x, 0.01)
                    xs01.append(s); ys01.append(m01)
            if xs99:
                ax4.plot(xs99, ys99, color=MDL_COLOR[model], ls=MDL_LS[model],
                         marker=MDL_MK[model], ms=MDL_MS[model], lw=1.5,
                         alpha=0.9, label=f"{MDL_LABEL[model]} Q99")
            if xs01:
                ax4.plot(xs01, ys01, color=MDL_COLOR[model], ls=":",
                         marker=MDL_MK[model], ms=MDL_MS[model]-1, lw=1.3,
                         alpha=0.7)

    # ── unified legend ─────────────────────────────────────────────────────────
    model_handles = [
        Line2D([0],[0], color=MDL_COLOR[m], ls=MDL_LS[m], marker=MDL_MK[m],
               ms=MDL_MS[m], lw=1.6, label=MDL_LABEL[m])
        for m in ALL_MODELS
    ]
    gt_handle = Line2D([0],[0], color="black", lw=2.0,
                       label="Ground truth  (solid=Q99, dotted=Q01)")
    fig.legend(
        handles=model_handles + [gt_handle],
        loc="lower center", bbox_to_anchor=(0.5, -0.03),
        ncol=len(ALL_MODELS)+1, fontsize=9.5, framealpha=0.9,
        handlelength=2.2, columnspacing=1.3,
    )

    out = OUTDIR / f"diagnostics_{ts}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")

print("\nDone.")
