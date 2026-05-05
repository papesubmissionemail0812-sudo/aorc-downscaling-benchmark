import os
#!/usr/bin/env python3
"""
Compute SDRI metrics and save to JSON, then produce clean 12-panel figures
(4 metrics × 3 variables) with only one line per model (5 lines/panel max).

Layout per test set
-------------------
  Rows    : A) Variance  B) Distribution  C) Structure  D) Extreme
  Columns : Temperature | Precipitation | Humidity
  Lines   : Bicubic (grey dashed) + U-Net / cGAN / Diffusion / Hybrid
  Y-axis  : SDRI value (log scale)
  X-axis  : Scaling factor  2 → 32 (log2)

Also saves  eval_results/sdri_results.json  so reruns load from cache.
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
from scipy.special import rel_entr

# ─── paths ───────────────────────────────────────────────────────────────────
REPO   = Path(os.environ.get("AORC_BASE", str(Path(__file__).resolve().parent.parent))))
EVAL   = REPO / "eval_results" / "representative_eval"
PREDS  = EVAL / "predictions"
REF    = EVAL / "reference"
OUTDIR = REPO / "eval_results" / "figures"
CACHE  = REPO / "eval_results" / "sdri_results.json"
OUTDIR.mkdir(parents=True, exist_ok=True)

SCALES    = [2, 4, 8, 16, 32]
TEST_SETS = ["test_spatial", "test_temporal", "test_ood"]
VARS      = ["Temperature", "Precipitation", "Humidity"]
VAR_SHORT = {"Temperature": "temp", "Precipitation": "precip", "Humidity": "humidity"}
MODELS_ML = ["unet", "cgan", "diffusion", "unet_diffusion"]

# Broken / collapsed points to exclude
SKIP = {("cgan", "Precipitation", 8)}

# ── model visual style ────────────────────────────────────────────────────────
MDL_COLOR  = {
    "bicubic":       "#888888",
    "unet":          "#1f77b4",   # blue
    "cgan":          "#d62728",   # red
    "diffusion":     "#9467bd",   # purple
    "unet_diffusion":"#2ca02c",   # green
}
MDL_LS     = {"bicubic": "--", "unet": "-", "cgan": "-", "diffusion": "-", "unet_diffusion": "-"}
MDL_MARKER = {"bicubic": "X",  "unet": "*", "cgan": "o", "diffusion": "D", "unet_diffusion": "s"}
MDL_MS     = {"bicubic": 8,   "unet": 10,   "cgan": 7,   "diffusion": 7,   "unet_diffusion": 7}
MDL_LABEL  = {
    "bicubic": "Bicubic", "unet": "U-Net", "cgan": "cGAN",
    "diffusion": "Diffusion", "unet_diffusion": "Hybrid",
}

VARIO_BINS = 10
VARIO_PAIRS = 300
JS_BINS    = 256

# ═══════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════

def _s(x, n="x"):
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2: a = a[np.newaxis]
    assert a.ndim == 3
    return a

def sdri_variance(y, x):
    y, x = _s(y), _s(x)
    n = y.shape[0]
    vy  = sum(float(np.mean((y[i]-float(np.mean(y[i])))**2)) for i in range(n)) / n
    vr  = sum(float(np.mean((y[i]-x[i])**2)) for i in range(n)) / n
    return float(np.clip(1 - vr / max(vy, 1e-12), 0, 1))

def _jsd(a, b, nb):
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    if hi <= lo: lo -= 1; hi += 1
    e = np.linspace(lo, hi, nb+1)
    ha, _ = np.histogram(a, bins=e, density=True)
    hb, _ = np.histogram(b, bins=e, density=True)
    ha = ha.astype(float)+1e-12; ha /= ha.sum()
    hb = hb.astype(float)+1e-12; hb /= hb.sum()
    m = 0.5*(ha+hb)
    return float(0.5*np.sum(rel_entr(ha,m)) + 0.5*np.sum(rel_entr(hb,m)))

def sdri_distribution(y, x):
    y, x = _s(y), _s(x)
    yf = y.ravel().astype(float); xf = x.ravel().astype(float)
    jb = max(_jsd(yf, np.full_like(yf, yf.mean()), JS_BINS), 1e-10)
    return float(np.clip(1 - _jsd(yf, xf, JS_BINS) / jb, 0, 1))

def _vp(z, rng, nb, mp):
    z = z.astype(float); h, w = z.shape
    ml = max(h,w)/2; e = np.linspace(0, ml, nb+1)
    ss = np.zeros(nb); cc = np.zeros(nb, int)
    for _ in range(40):
        if np.all(cc >= mp): break
        B = 30_000
        i1=rng.integers(0,h,B); j1=rng.integers(0,w,B)
        i2=rng.integers(0,h,B); j2=rng.integers(0,w,B)
        d=np.hypot(i2-i1, j2-j1); mk=d>0
        b=np.clip(np.searchsorted(e[1:], d[mk], side="right"), 0, nb-1)
        hs=0.5*(z[i1[mk],j1[mk]]-z[i2[mk],j2[mk]])**2
        for bi in range(nb):
            if cc[bi]>=mp: continue
            sel=np.flatnonzero(b==bi)
            if not len(sel): continue
            t=min(mp-cc[bi], len(sel))
            ss[bi]+=hs[sel[:t]].sum(); cc[bi]+=t
    g=np.full(nb, np.nan); v=cc>0; g[v]=ss[v]/cc[v]
    return g, cc.astype(float)

def _mv(stack, rng):
    gs=np.zeros(VARIO_BINS); gc=np.zeros(VARIO_BINS)
    for i in range(stack.shape[0]):
        g,c=_vp(stack[i], rng, VARIO_BINS, VARIO_PAIRS)
        m=np.isfinite(g)&(c>0); gs[m]+=g[m]*c[m]; gc[m]+=c[m]
    gm=np.full(VARIO_BINS,np.nan); v=gc>0; gm[v]=gs[v]/gc[v]
    return gm, gc

def _vd(ga, gb, w):
    m=np.isfinite(ga)&np.isfinite(gb)&(w>0)
    if not m.any(): return 0.0
    den=float(np.sum(w[m]*(ga[m]+1e-10)))
    return 0.0 if den<=0 else float(np.sum(w[m]*np.abs(ga[m]-gb[m])))/den

def sdri_structure(y, x, rng):
    y, x = _s(y), _s(x)
    gy,wy = _mv(y, rng); gx,_ = _mv(x, rng)
    dd = _vd(gy, np.zeros_like(gy), wy)
    dn = _vd(gy, gx, wy)
    return float(np.clip(1 - dn/max(dd,1e-12), 0, 1))

def sdri_extreme(y, x, var_name):
    y, x = _s(y), _s(x)
    N=y.shape[0]; yh=[]; yl=[]; xh=[]; xl=[]; bq=[]
    for i in range(N):
        mu=float(np.mean(y[i]))
        yh.append(float(np.quantile(y[i],.99))); yl.append(float(np.quantile(y[i],.01)))
        xh.append(float(np.quantile(x[i],.99))); xl.append(float(np.quantile(x[i],.01)))
        bq.append(mu)
    yh,yl,xh,xl,bq = map(np.array,[yh,yl,xh,xl,bq])
    def r(a,b): return float(np.sqrt(np.mean((a-b)**2)))
    rh=float(np.clip(1-r(yh,xh)/max(r(yh,bq),1e-12),0,1))
    rl=float(np.clip(1-r(yl,xl)/max(r(yl,bq),1e-12),0,1))
    return rh if var_name=="Precipitation" else float(np.mean([rh,rl]))

def compute_all(y, x, var_name, rng):
    sub = np.random.default_rng(int(rng.integers(0,2**31)))
    return {
        "variance":     sdri_variance(y, x),
        "distribution": sdri_distribution(y, x),
        "structure":    sdri_structure(y, x, sub),
        "extreme":      sdri_extreme(y, x, var_name),
    }

def load_arr(path, stoch=False):
    a = np.load(path, mmap_mode="r")
    if stoch and a.ndim==4: a=a[0]
    return np.asarray(a, dtype=np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# Compute or load from cache
# ═══════════════════════════════════════════════════════════════════════════

if CACHE.exists():
    print(f"Loading cached results from {CACHE}")
    with open(CACHE) as f:
        results = json.load(f)
    # convert string scale keys back to int
    def _int_keys(d):
        if not isinstance(d, dict): return d
        new = {}
        for k,v in d.items():
            try: k = int(k)
            except (ValueError, TypeError): pass
            new[k] = _int_keys(v)
        return new
    results = _int_keys(results)
else:
    print("No cache found — computing SDRI metrics ...")
    results = {}

    for ts in TEST_SETS:
        print(f"\n{'='*60}\n{ts}\n{'='*60}")
        results[ts] = {}
        for var in VARS:
            short = VAR_SHORT[var]
            print(f"  {var} ...", flush=True)
            rng = np.random.default_rng({"Temperature":0,"Precipitation":1,"Humidity":2}[var])
            y = load_arr(REF / ts / "targets" / f"{short}.npy")
            results[ts][var] = {}

            # bicubic
            results[ts][var]["bicubic"] = {}
            for s in SCALES:
                x = load_arr(REF / ts / "bicubic" / short / f"{s}x.npy")
                results[ts][var]["bicubic"][s] = compute_all(y, x, var, rng)
                print(f"    bicubic {s}x", flush=True)

            # ML models
            for model in MODELS_ML:
                stoch = model in ("diffusion","unet_diffusion")
                results[ts][var][model] = {}
                for s in SCALES:
                    if (model, var, s) in SKIP:
                        print(f"    SKIP {model} {var} {s}x"); continue
                    fp = PREDS / ts / model / short / f"{s}x.npy"
                    if not fp.exists(): print(f"    MISSING {fp}"); continue
                    x = load_arr(fp, stoch=stoch)
                    results[ts][var][model][s] = compute_all(y, x, var, rng)
                print(f"    {MDL_LABEL[model]} done", flush=True)

    # save cache (convert int keys to str for JSON)
    def _str_keys(d):
        if not isinstance(d, dict): return d
        return {str(k): _str_keys(v) for k, v in d.items()}

    with open(CACHE, "w") as f:
        json.dump(_str_keys(results), f, indent=2)
    print(f"\nCache saved → {CACHE}")


# ═══════════════════════════════════════════════════════════════════════════
# Plot  —  12-panel grid  (4 metrics × 3 variables), 5 lines per panel
# ═══════════════════════════════════════════════════════════════════════════

METRICS = [
    ("variance",     "Variance"),
    ("distribution", "Distribution"),
    ("structure",    "Structure"),
    ("extreme",      "Extreme"),
]
METRIC_LABELS = {
    "variance":     "SDRI Variance",
    "distribution": "SDRI Distribution",
    "structure":    "SDRI Structure",
    "extreme":      "SDRI Extreme",
}

TEST_TITLES = {
    "test_spatial":  "Spatial generalisation — NE region",
    "test_temporal": "Temporal generalisation — SW region (training region)",
    "test_ood":      "Spatio-temporal OOD — NE region, held-out year",
}

ALL_MODELS = ["bicubic"] + MODELS_ML

# variable-specific column background tints
COL_BG = {
    "Temperature":  "#eaf2fb",
    "Precipitation":"#fef9e7",
    "Humidity":     "#eafaf1",
}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
})

for ts in TEST_SETS:
    fig, axes = plt.subplots(
        4, 3, figsize=(13, 13),
        sharex=True, sharey=False,
        gridspec_kw={"hspace": 0.38, "wspace": 0.28},
    )
    fig.suptitle(TEST_TITLES[ts], fontsize=13, fontweight="bold", y=1.01)

    # column headers (variable names)
    for ci, var in enumerate(VARS):
        axes[0, ci].set_title(var, fontsize=11, fontweight="bold",
                              color="white",
                              bbox=dict(boxstyle="round,pad=0.35",
                                        facecolor=MDL_COLOR["unet"] if ci==0
                                        else MDL_COLOR["cgan"] if ci==1
                                        else "#2ca02c",
                                        alpha=0.0))  # just for spacing

    for ri, (metric_key, metric_short) in enumerate(METRICS):
        for ci, var in enumerate(VARS):
            ax = axes[ri, ci]
            ax.set_facecolor(COL_BG[var])

            # column/row labels
            if ri == 0:
                ax.set_title(var, fontsize=10.5, fontweight="bold", pad=5)
            if ci == 0:
                ax.set_ylabel(METRIC_LABELS[metric_key], fontsize=9)

            # axes formatting
            ax.set_xscale("log", base=2)
            ax.set_xticks(SCALES)
            ax.set_xticklabels([str(s) for s in SCALES])
            ax.xaxis.set_minor_locator(mticker.NullLocator())
            ax.set_yscale("log")
            ax.set_ylim(0.05, 1.25)
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.2g}"))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.axhline(1.0, color="grey", ls=":", lw=0.8, alpha=0.7, zorder=0)
            ax.grid(True, alpha=0.2, which="major")

            if ri == len(METRICS)-1:
                ax.set_xlabel("Scaling factor", fontsize=9)

            # row label on right side
            if ci == 2:
                ax.yaxis.set_label_position("right")
                twin = ax.twinx()
                twin.set_ylabel(f"{chr(65+ri)}) {metric_short}",
                                fontsize=9.5, fontweight="bold", rotation=270,
                                labelpad=14, va="bottom")
                twin.set_yticks([])
                twin.set_yticklabels([])
                twin.spines[["top","right","bottom","left"]].set_visible(False)

            # plot each model
            var_data = results.get(ts, {}).get(var, {})
            for model in ALL_MODELS:
                mdata = var_data.get(model, {})
                xs, ys = [], []
                for s in SCALES:
                    if s in mdata and metric_key in mdata[s]:
                        v = mdata[s][metric_key]
                        xs.append(s)
                        ys.append(max(v, 0.05))   # clip to log floor
                if xs:
                    ax.plot(xs, ys,
                            color=MDL_COLOR[model],
                            ls=MDL_LS[model],
                            marker=MDL_MARKER[model],
                            ms=MDL_MS[model], lw=1.6, alpha=0.9,
                            zorder=3 if model != "bicubic" else 2)

    # ── unified legend below the figure ──────────────────────────────────────
    handles = [
        Line2D([0],[0],
               color=MDL_COLOR[m], ls=MDL_LS[m],
               marker=MDL_MARKER[m], ms=MDL_MS[m],
               lw=1.6, label=MDL_LABEL[m])
        for m in ALL_MODELS
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.03), ncol=len(ALL_MODELS),
               fontsize=10, framealpha=0.9, handlelength=2.2,
               columnspacing=1.5)

    out = OUTDIR / f"sdri_clean_{ts}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")

print("Done.")
