import os
#!/usr/bin/env python3
"""
SDRI-above-baseline scatter plots.

For each test set (test_spatial, test_temporal, test_ood) produce a 2×2 figure
with one panel per recoverability metric:
  A) SDRI Variance   B) SDRI Distribution
  C) SDRI Structure  D) SDRI Extreme

X-axis: bicubic SDRI at each scale (per variable)
Y-axis: model_SDRI − bicubic_SDRI  (performance above baseline)

Colors   → variable   : Temperature=tab:blue, Precipitation=tab:orange, Humidity=tab:green
Markers  → model      : U-Net=★, cGAN=●, Diffusion=◆, Hybrid=■
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import rel_entr

# ─── paths ──────────────────────────────────────────────────────────────────
REPO   = Path(os.environ.get("AORC_BASE", str(Path(__file__).resolve().parent.parent))))
EVAL   = REPO / "eval_results" / "representative_eval"
PREDS  = EVAL / "predictions"
REF    = EVAL / "reference"
OUTDIR = REPO / "eval_results" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

SCALES     = [2, 4, 8, 16, 32]
TEST_SETS  = ["test_spatial", "test_temporal", "test_ood"]
VARS       = ["Temperature", "Precipitation", "Humidity"]
VAR_SHORT  = {"Temperature": "temp", "Precipitation": "precip", "Humidity": "humidity"}
MODELS     = ["unet", "cgan", "diffusion", "unet_diffusion"]
MODEL_LABEL= {"unet": "U-Net", "cgan": "cGAN",
              "diffusion": "Diffusion", "unet_diffusion": "Hybrid"}

# visual style matching the 2×2 reference figure
VAR_COLOR  = {"Temperature": "tab:blue", "Precipitation": "tab:orange", "Humidity": "tab:green"}
MDL_MARKER = {"unet": "*",  "cgan": "o", "diffusion": "D", "unet_diffusion": "s"}
MDL_MS     = {"unet": 10,   "cgan": 8,   "diffusion": 8,   "unet_diffusion": 8}

VARIO_BINS      = 10
VARIO_PAIRS_BIN = 300   # fast approximation; enough for rank ordering
N_BINS_JS       = 256


# ═══════════════════════════════════════════════════════════════════════════
# Metric helpers (self-contained; no external script dependencies)
# ═══════════════════════════════════════════════════════════════════════════

def _s(x, name="x"):
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2: a = a[np.newaxis]
    assert a.ndim == 3, f"{name} must be (N,H,W); got {a.shape}"
    return a


def sdri_variance(y, x):
    y, x = _s(y,"y"), _s(x,"x")
    n = y.shape[0]
    var_y = sum(float(np.mean((y[i]-float(np.mean(y[i])))**2)) for i in range(n)) / n
    var_res = sum(float(np.mean((y[i]-x[i])**2)) for i in range(n)) / n
    return float(np.clip(1.0 - var_res / max(var_y, 1e-12), 0.0, 1.0))


def _jsd(a, b, n_bins):
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi <= lo: lo -= 1.0; hi += 1.0
    edges = np.linspace(lo, hi, n_bins+1)
    ha, _ = np.histogram(a, bins=edges, density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    ha = ha.astype(np.float64) + 1e-12; ha /= ha.sum()
    hb = hb.astype(np.float64) + 1e-12; hb /= hb.sum()
    m = 0.5*(ha+hb)
    return float(0.5*np.sum(rel_entr(ha,m)) + 0.5*np.sum(rel_entr(hb,m)))


def sdri_distribution(y, x, n_bins=N_BINS_JS):
    y, x = _s(y,"y"), _s(x,"x")
    y_flat = y.ravel().astype(np.float64)
    x_flat = x.ravel().astype(np.float64)
    mu = float(np.mean(y_flat))
    bar = np.full_like(y_flat, mu)
    jsd_bar = max(_jsd(y_flat, bar, n_bins), 1e-10)
    jsd_x   = _jsd(y_flat, x_flat, n_bins)
    return float(np.clip(1.0 - jsd_x / jsd_bar, 0.0, 1.0))


def _vario_profile(z, rng, n_bins, max_pairs):
    z = np.asarray(z, dtype=np.float64)
    h, w = z.shape
    max_lag = max(h,w) / 2.0
    edges = np.linspace(0.0, max_lag, n_bins+1)
    sums  = np.zeros(n_bins); counts = np.zeros(n_bins, dtype=np.int64)
    batch = 30_000
    for _ in range(40):
        if np.all(counts >= max_pairs): break
        i1=rng.integers(0,h,batch); j1=rng.integers(0,w,batch)
        i2=rng.integers(0,h,batch); j2=rng.integers(0,w,batch)
        d = np.hypot(i2-i1, j2-j1); mask = d>0
        b = np.clip(np.searchsorted(edges[1:], d[mask], side="right"), 0, n_bins-1)
        diff = z[i1[mask],j1[mask]] - z[i2[mask],j2[mask]]
        hs = 0.5*diff*diff
        for bi in range(n_bins):
            if counts[bi]>=max_pairs: continue
            sel=np.flatnonzero(b==bi)
            if len(sel)==0: continue
            take=min(int(max_pairs-counts[bi]), len(sel))
            sums[bi]+=hs[sel[:take]].sum(); counts[bi]+=take
    gamma = np.full(n_bins, np.nan)
    v = counts>0; gamma[v] = sums[v]/counts[v]
    return gamma, counts.astype(float)


def _vario_dist(ga, gb, w, eps=1e-10):
    m = np.isfinite(ga)&np.isfinite(gb)&(w>0)
    if not m.any(): return 0.0
    den=float(np.sum(w[m]*(ga[m]+eps)))
    return 0.0 if den<=0 else float(np.sum(w[m]*np.abs(ga[m]-gb[m])))/den


def _mean_vario(stack, rng, n_bins, pairs):
    """Average variogram profile over N frames."""
    N = stack.shape[0]
    gsum=np.zeros(n_bins); gcnt=np.zeros(n_bins)
    for i in range(N):
        g,c = _vario_profile(stack[i], rng, n_bins, pairs)
        m=np.isfinite(g)&(c>0); gsum[m]+=g[m]*c[m]; gcnt[m]+=c[m]
    gm=np.full(n_bins,np.nan); v=gcnt>0; gm[v]=gsum[v]/gcnt[v]
    return gm, gcnt


def sdri_structure(y, x, rng, n_bins=VARIO_BINS, pairs=VARIO_PAIRS_BIN):
    y, x = _s(y,"y"), _s(x,"x")
    gy, wy = _mean_vario(y, rng, n_bins, pairs)
    gx, _  = _mean_vario(x, rng, n_bins, pairs)
    gbar   = np.zeros_like(gy)
    d_den  = _vario_dist(gy, gbar, wy)
    d_num  = _vario_dist(gy, gx,   wy)
    return float(np.clip(1.0 - d_num/max(d_den,1e-12), 0.0, 1.0))


def sdri_extreme(y, x, var_name, q_hi=0.99, q_lo=0.01):
    """Average of high/low tail SDRI; precip: high tail only."""
    y, x = _s(y,"y"), _s(x,"x")
    N = y.shape[0]
    yq_hi=[]; yq_lo=[]; xq_hi=[]; xq_lo=[]; bq=[]
    for i in range(N):
        mu=float(np.mean(y[i]))
        yq_hi.append(float(np.quantile(y[i],q_hi)))
        yq_lo.append(float(np.quantile(y[i],q_lo)))
        xq_hi.append(float(np.quantile(x[i],q_hi)))
        xq_lo.append(float(np.quantile(x[i],q_lo)))
        bq.append(mu)
    yq_hi=np.array(yq_hi); yq_lo=np.array(yq_lo)
    xq_hi=np.array(xq_hi); xq_lo=np.array(xq_lo)
    bq=np.array(bq)
    def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
    r_hi=float(np.clip(1-rmse(yq_hi,xq_hi)/max(rmse(yq_hi,bq),1e-12),0,1))
    r_lo=float(np.clip(1-rmse(yq_lo,xq_lo)/max(rmse(yq_lo,bq),1e-12),0,1))
    return r_hi if var_name=="Precipitation" else float(np.mean([r_hi,r_lo]))


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_arr(path: Path, stochastic=False) -> np.ndarray:
    """Load .npy; stochastic arrays have shape (K,N,H,W) → take first member."""
    arr = np.load(path, mmap_mode="r")
    if stochastic and arr.ndim == 4:
        arr = arr[0]           # first ensemble member → (N,H,W)
    return np.asarray(arr, dtype=np.float32)


def compute_all_sdri(y, x, var_name, rng):
    """Return dict with keys 'variance','distribution','structure','extreme'."""
    sub = np.random.default_rng(int(rng.integers(0, 2**31)))
    return {
        "variance":     sdri_variance(y, x),
        "distribution": sdri_distribution(y, x),
        "structure":    sdri_structure(y, x, sub),
        "extreme":      sdri_extreme(y, x, var_name),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main computation loop
# ═══════════════════════════════════════════════════════════════════════════

# results[test_set][var][model][scale][metric] = float
results: dict = {}

for ts in TEST_SETS:
    print(f"\n{'='*60}\n{ts}\n{'='*60}")
    results[ts] = {}
    for var in VARS:
        short = VAR_SHORT[var]
        print(f"  {var} ...", flush=True)
        rng = np.random.default_rng({"Temperature":0,"Precipitation":1,"Humidity":2}[var])

        # ground-truth
        y = load_arr(REF / ts / "targets" / f"{short}.npy")  # (100,512,512)

        results[ts][var] = {}

        # bicubic baseline
        results[ts][var]["bicubic"] = {}
        for s in SCALES:
            x_bc = load_arr(REF / ts / "bicubic" / short / f"{s}x.npy")
            results[ts][var]["bicubic"][s] = compute_all_sdri(y, x_bc, var, rng)
            print(f"    bicubic {s}x done", flush=True)

        # ML models
        for model in MODELS:
            stoch = model in ("diffusion", "unet_diffusion")
            results[ts][var][model] = {}
            for s in SCALES:
                fpath = PREDS / ts / model / short / f"{s}x.npy"
                if not fpath.exists():
                    print(f"    MISSING: {fpath}")
                    continue
                x_ml = load_arr(fpath, stochastic=stoch)
                results[ts][var][model][s] = compute_all_sdri(y, x_ml, var, rng)
            print(f"    {MODEL_LABEL[model]} done", flush=True)

print("\nAll metrics computed. Building plots ...")


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

METRICS = [
    ("variance",     "A) SDRI Variance",      "Variance recoverability above bicubic"),
    ("distribution", "B) SDRI Distribution",  "Distributional recoverability above bicubic"),
    ("structure",    "C) SDRI Structure",      "Structural recoverability above bicubic"),
    ("extreme",      "D) SDRI Extreme",        "Extreme recoverability above bicubic"),
]

TEST_TITLES = {
    "test_spatial":  "Spatial generalisation (NE region)",
    "test_temporal": "Temporal generalisation (SW region)",
    "test_ood":      "Spatio-temporal OOD (NE region, held-out year)",
}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12,
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
})

for ts in TEST_SETS:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(TEST_TITLES[ts], fontsize=14, fontweight="bold", y=1.01)

    panel_ax = [axes[0,0], axes[0,1], axes[1,0], axes[1,1]]

    for ax, (metric_key, panel_title, ylabel) in zip(panel_ax, METRICS):
        ax.axhline(0.0, color="grey", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(panel_title, loc="left", fontweight="bold")
        ax.set_xlabel("Bicubic SDRI (baseline)")
        ax.set_ylabel("Δ SDRI (model − bicubic)")
        ax.grid(True, alpha=0.25)

        for var in VARS:
            color = VAR_COLOR[var]
            bc_vals = results[ts][var]["bicubic"]  # {scale: {metric: float}}

            for model in MODELS:
                marker = MDL_MARKER[model]
                ms     = MDL_MS[model]
                ml_vals = results[ts][var].get(model, {})

                xs_plot, ys_plot = [], []
                for s in SCALES:
                    if s not in ml_vals or s not in bc_vals:
                        continue
                    x_val = bc_vals[s][metric_key]
                    y_val = ml_vals[s][metric_key] - x_val
                    xs_plot.append(x_val)
                    ys_plot.append(y_val)

                if xs_plot:
                    ax.plot(
                        xs_plot, ys_plot,
                        marker=marker, markersize=ms,
                        color=color, linestyle="-", linewidth=1.2,
                        alpha=0.85,
                        # no label here — legend built separately
                    )

    # ── combined legend (variable × model) ──────────────────────────────
    from matplotlib.lines import Line2D
    import matplotlib.patches as mpatches

    var_handles = [
        Line2D([0],[0], color=VAR_COLOR[v], linewidth=2.5, label=v)
        for v in VARS
    ]
    mdl_handles = [
        Line2D([0],[0], marker=MDL_MARKER[m], color="grey",
               markersize=MDL_MS[m], linestyle="None", label=MODEL_LABEL[m])
        for m in MODELS
    ]
    ref_handle  = Line2D([0],[0], color="grey", linestyle="--",
                         linewidth=1.0, label="Bicubic baseline (Δ=0)")

    fig.legend(
        handles=var_handles + [mpatches.Patch(alpha=0)] + mdl_handles + [ref_handle],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=len(var_handles) + 1 + len(mdl_handles) + 1,
        fontsize=10,
        framealpha=0.9,
        handlelength=1.6,
        columnspacing=1.0,
    )

    fig.tight_layout()
    out = OUTDIR / f"sdri_above_baseline_{ts}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")

print("Done.")
