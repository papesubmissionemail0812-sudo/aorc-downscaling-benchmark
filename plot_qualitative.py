#!/usr/bin/env python
"""
Qualitative comparison — one figure per variable.

Columns: GT | Bicubic | U-Net | cGAN | Diff.(1–3) | U-Net+Diff.(1–3)
Rows:    one block per scaling factor (2× … 32×); each block = field row + residual row.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
import numpy as np
from pathlib import Path
from scipy.ndimage import zoom as ndz

# ── paths ─────────────────────────────────────────────────────────────────────
BASE = Path(os.environ.get("AORC_BASE", "."))
REF  = BASE / "eval_results/representative_eval/reference"
PRED = BASE / "eval_results/representative_eval/predictions"
OUTDIR = BASE / "eval_results/figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

TEST_SET   = "test_ood"
SCALES     = [2, 4, 8, 16, 32]
N_ENS_SHOW = 3

DET_MODELS = ["bicubic", "unet"]
DET_LABELS = ["Bicubic\n(baseline)", "U-Net"]
ENS_MODELS = ["diffusion"]
ENS_LABELS = ["Diffusion"]
N_DATA_COLS = 1 + len(DET_MODELS) + len(ENS_MODELS) * N_ENS_SHOW

UNITS  = {"precip": "mm", "humidity": "g kg⁻¹", "temp": "°C"}
TITLES = {"precip": "Precipitation", "humidity": "Specific Humidity", "temp": "Temperature"}

FIELD_CMAP = {"precip": "Blues", "humidity": "turbo", "temp": "coolwarm"}
RES_CMAP   = "RdBu"

# ── font sizes ────────────────────────────────────────────────────────────────
FS = dict(
    suptitle   = 18,
    scale_lbl  = 22,
    col_header = 14,
    row_header = 13,
    cbar_tick  = 27,   # 3× original
    cbar_label = 30,   # 3× original
    sample_idx = 9,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def fmt_tick(v):
    """Format a colorbar tick value cleanly."""
    if v == 0:
        return "0"
    mag = abs(v)
    if mag >= 100:
        return f"{v:.0f}"
    elif mag >= 10:
        return f"{v:.1f}"
    elif mag >= 1:
        return f"{v:.2f}"
    else:
        return f"{v:.3g}"


def set_3_ticks(cb, vmin, vmid, vmax):
    """Set exactly 3 ticks: positions offset 7% inward so end labels don't overflow."""
    span = vmax - vmin if vmax != vmin else 1.0
    offset = 0.07 * span
    cb.set_ticks([vmin + offset, vmid, vmax - offset])
    cb.set_ticklabels([fmt_tick(vmin), fmt_tick(vmid), fmt_tick(vmax)])
    cb.ax.tick_params(labelsize=FS["cbar_tick"])


# ── loaders ───────────────────────────────────────────────────────────────────

def load_target(variable):
    arr = np.load(REF / TEST_SET / "targets" / f"{variable}.npy").astype(np.float32)
    if variable == "temp":
        arr -= 273.15
    if variable == "humidity":
        arr *= 1000.0
    return arr


def load_det(model, variable, scale):
    if model == "bicubic":
        p = REF / TEST_SET / "bicubic" / variable / f"{scale}x.npy"
    else:
        p = PRED / TEST_SET / model / variable / f"{scale}x.npy"
    arr = np.load(p).astype(np.float32)
    if variable == "temp":
        arr -= 273.15
    if variable == "humidity":
        arr *= 1000.0
    return arr


def load_ens(model, variable, scale):
    arr = np.load(PRED / TEST_SET / model / variable / f"{scale}x.npy").astype(np.float32)
    if variable == "temp":
        arr -= 273.15
    if variable == "humidity":
        arr *= 1000.0
    return arr


def load_lr(variable, scale, idx):
    lr = np.load(REF / TEST_SET / "inputs" / variable / f"{scale}x.npy")[idx]
    if variable == "temp":
        lr = lr - 273.15
    if variable == "humidity":
        lr = lr * 1000.0
    factor = 512 / lr.shape[0]
    return ndz(lr, factor, order=0).astype(np.float32)


# ── sample selection ──────────────────────────────────────────────────────────

def _precip_wetness_scores(targets):
    t = np.asarray(targets, dtype=np.float64)
    flat = t.reshape(t.shape[0], -1)
    score = flat.sum(axis=1) + 50.0 * flat.max(axis=1) + 200.0 * (t > 0.05).sum(axis=(1, 2))
    score[flat.max(axis=1) < 1e-6] = -np.inf
    return score


def pick_samples(targets, variable, n):
    if variable == "precip":
        scores = _precip_wetness_scores(targets)
        order  = np.argsort(scores)[::-1]
        out    = [int(order[j]) for j in range(len(order))
                  if np.isfinite(scores[order[j]]) and len(out := []) + 1]
        # simpler loop:
        out = []
        for j in range(len(order)):
            if len(out) >= n:
                break
            if np.isfinite(scores[order[j]]):
                out.append(int(order[j]))
        if len(out) < n:
            raise RuntimeError(f"Need {n} non-dry precip samples, found {len(out)}.")
        return out
    means      = targets.mean(axis=(1, 2))
    sorted_idx = np.argsort(means)[::-1]
    N   = len(sorted_idx)
    pos = np.round(np.linspace(0.40 * N, 0.95 * N, n)).astype(int)
    pos = np.clip(pos, 0, N - 1)
    return [int(sorted_idx[N - 1 - p]) for p in pos]


# ── column headers ────────────────────────────────────────────────────────────

def build_headers():
    headers = ["Ground Truth"] + DET_LABELS
    for lbl in ENS_LABELS:
        for k in range(1, N_ENS_SHOW + 1):
            headers.append(f"{lbl}\n(sample {k})")
    return headers


def equalize_field_residual_heights(fig, pairs):
    fig.canvas.draw()
    for ax_t, ax_b in pairs:
        pt, pb = ax_t.get_position(), ax_b.get_position()
        h = min(pt.height, pb.height)
        for ax, p in ((ax_t, pt), (ax_b, pb)):
            ax.set_position([p.x0, p.y0 + 0.5 * (p.height - h), p.width, h])


# ── figure builder ────────────────────────────────────────────────────────────

def make_figure(variable):
    print(f"  plotting {variable} …")

    targets    = load_target(variable)
    sample_ids = pick_samples(targets, variable, n=len(SCALES))
    col_headers = build_headers()
    cmap_f      = FIELD_CMAP[variable]

    fig_w = 3.0 + N_DATA_COLS * 2.1 + 0.7
    fig_h = len(SCALES) * 5.4

    fig   = plt.figure(figsize=(fig_w, fig_h))
    outer = gridspec.GridSpec(
        len(SCALES), 1, figure=fig,
        hspace=0.28, left=0.04, right=0.96, top=0.955, bottom=0.015,
    )

    for si, (scale, s_idx) in enumerate(zip(SCALES, sample_ids)):
        gt  = targets[s_idx]
        lr  = load_lr(variable, scale, s_idx)

        det_preds = [load_det(m, variable, scale)[s_idx] for m in DET_MODELS]

        ens_preds = []
        for m in ENS_MODELS:
            arr = load_ens(m, variable, scale)
            if arr.shape[0] < N_ENS_SHOW:
                raise RuntimeError(f"{m} {variable} {scale}x: need ≥{N_ENS_SHOW} members")
            for k in range(N_ENS_SHOW):
                ens_preds.append(arr[k, s_idx])

        all_preds = det_preds + ens_preds

        vmin_f = float(np.nanmin(gt))
        vmax_f = float(np.nanmax(gt))
        if vmax_f <= vmin_f:
            vmax_f = vmin_f + 1.0
        vmid_f = 0.5 * (vmin_f + vmax_f)

        rmax = max(float(np.abs(p - gt).max()) for p in all_preds)
        rmax = max(rmax, 1e-6)

        # width_ratios: [scale-label | data cols... | cbar_field | cbar_res]
        # Scale label column is 0.8× a data column so text has room
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1 + N_DATA_COLS + 2,
            subplot_spec=outer[si],
            wspace=0.04, hspace=0.12,
            width_ratios=[0.8] + [1.0] * N_DATA_COLS + [0.038, 0.038],
            height_ratios=[1.0, 1.0],
        )

        # ── scale-factor label (left of everything) ───────────────────────
        ax_lbl = fig.add_subplot(inner[:, 0])
        ax_lbl.axis("off")
        ax_lbl.text(
            0.5, 0.5, f"{scale}×",
            ha="center", va="center",
            fontsize=FS["scale_lbl"], fontweight="bold",
            transform=ax_lbl.transAxes,
        )

        # ── top row: field images ─────────────────────────────────────────
        fields = [gt] + all_preds
        im_f   = None
        ax_top_list = []
        for ci, field in enumerate(fields):
            ax = fig.add_subplot(inner[0, ci + 1])
            ax_top_list.append(ax)
            im_f = ax.imshow(field, cmap=cmap_f,
                             norm=Normalize(vmin=vmin_f, vmax=vmax_f),
                             interpolation="nearest", aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            if si == 0:
                ax.set_title(col_headers[ci], fontsize=FS["col_header"],
                             fontweight="bold", pad=5)


        cax_f = fig.add_subplot(inner[0, 1 + N_DATA_COLS])
        cb_f  = fig.colorbar(im_f, cax=cax_f)
        set_3_ticks(cb_f, vmin_f, vmid_f, vmax_f)
        cb_f.set_label(UNITS[variable], fontsize=FS["cbar_label"], labelpad=4)

        # ── bottom row: LR input + residuals ─────────────────────────────
        ax_lr = fig.add_subplot(inner[1, 1])
        ax_lr.imshow(lr, cmap=cmap_f,
                     norm=Normalize(vmin=vmin_f, vmax=vmax_f),
                     interpolation="nearest", aspect="equal")
        ax_lr.set_xticks([]); ax_lr.set_yticks([])
        if si == 0:
            ax_lr.text(0.5, -0.06, "LR input\n(nearest)",
                       ha="center", va="top", transform=ax_lr.transAxes,
                       fontsize=FS["row_header"], fontweight="bold")

        im_r       = None
        ax_bot_list = [ax_lr]
        first_res_ax = None
        for ci, pred in enumerate(all_preds):
            res = pred - gt
            ax  = fig.add_subplot(inner[1, ci + 2])
            ax_bot_list.append(ax)
            im_r = ax.imshow(res, cmap=RES_CMAP,
                             norm=Normalize(vmin=-rmax, vmax=rmax),
                             interpolation="nearest", aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            if si == 0 and ci == 0:
                first_res_ax = ax

        if si == 0 and first_res_ax is not None:
            first_res_ax.text(0.5, -0.06, "Residual\n(pred − GT)",
                              ha="center", va="top",
                              transform=first_res_ax.transAxes,
                              fontsize=FS["row_header"], fontweight="bold")

        cax_r = fig.add_subplot(inner[1, 1 + N_DATA_COLS + 1])
        cb_r  = fig.colorbar(im_r, cax=cax_r)
        set_3_ticks(cb_r, -rmax, 0.0, rmax)
        cb_r.set_label(UNITS[variable], fontsize=FS["cbar_label"], labelpad=4)

        equalize_field_residual_heights(fig, list(zip(ax_top_list, ax_bot_list)))

    fig.suptitle(
        f"{TITLES[variable]}  —  qualitative comparison  ({TEST_SET.replace('_', ' ')})",
        fontsize=FS["suptitle"], fontweight="bold",
    )

    out = OUTDIR / f"qualitative_{variable}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"  saved → {out}")


if __name__ == "__main__":
    for var in ["precip", "humidity", "temp"]:
        make_figure(var)
    print("Done.")
