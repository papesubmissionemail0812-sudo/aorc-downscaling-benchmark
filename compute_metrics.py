#!/usr/bin/env python
"""
Compute evaluation metrics from the representative .npy prediction files.

Loads:
  eval_results/representative_eval/reference/{test_set}/
    indices.npy, targets/{variable}.npy,
    bicubic/{variable}/{scale}x.npy

  eval_results/representative_eval/predictions/{test_set}/{model}/{variable}/{scale}x.npy
    (100, 512, 512) for unet / cgan / bicubic
    (5, 100, 512, 512) for diffusion / unet_diffusion

Saves one CSV per variable:
  eval_results/metrics/{variable}_metrics.csv

CSV layout
  index   = metric name (one row per scalar, multiple rows per curve)
  columns = {model}_{scale}x_{test_set}   →  75 = 5 models × 5 scales × 3 test-sets

Also saves:
  eval_results/metrics/meta.json   (bin edges, lag values used in curve metrics)
"""
from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_msssim import ms_ssim as _pt_ms_ssim
from scipy.ndimage import uniform_filter
from scipy.stats import wasserstein_distance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_DIR   = Path(__file__).resolve().parents[1]
REP_EVAL_DIR  = PROJECT_DIR / "eval_results" / "representative_eval"
OUT_DIR       = PROJECT_DIR / "eval_results" / "metrics"

VARIABLES     = ["precip", "humidity", "temp"]
SCALES        = [2, 4, 8, 16, 32]
TEST_SETS     = ["test_ood", "test_spatial", "test_temporal"]
MODELS        = ["bicubic", "unet", "cgan", "diffusion", "unet_diffusion"]
ENSEMBLE_MODELS = {"diffusion", "unet_diffusion"}   # shape (5, N, H, W)

VARIOGRAM_LAGS = [1, 2, 4, 8, 16, 32, 64]   # pixels
TEMPORAL_LAGS  = list(range(1, 11))           # sample lags (1..10)
N_PSD_BINS     = 64
N_PDF_BINS     = 50
N_CCDF_BINS    = 50


# ─────────────────────────────────────────────────────────────────────────────
# Radial PSD
# ─────────────────────────────────────────────────────────────────────────────

def _radial_psd_single(field: np.ndarray) -> np.ndarray:
    """Per-field radial PSD, same method as evaluate.py (fftshift, bincount)."""
    f = field - np.nanmean(field)
    f = np.nan_to_num(f)
    F = np.fft.fft2(f)
    Fs = np.fft.fftshift(F)
    mag = np.abs(Fs) ** 2
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yi, xi = np.ogrid[:h, :w]
    r = np.round(np.sqrt((xi - cx) ** 2 + (yi - cy) ** 2)).astype(int)
    psd = np.bincount(r.ravel(), mag.ravel())
    cnt = np.bincount(r.ravel())
    return psd / (cnt + 1e-10)


def mean_radial_psd(fields: np.ndarray) -> np.ndarray:
    """Average radial PSD across N fields, truncated to N_PSD_BINS bins."""
    psds = [_radial_psd_single(fields[i]) for i in range(len(fields))]
    max_len = min(len(p) for p in psds)
    arr = np.stack([p[:max_len] for p in psds])
    avg = arr.mean(axis=0)
    # Bin the per-pixel radial PSD into N_PSD_BINS coarser bins
    n = len(avg)
    idx = np.round(np.linspace(0, n - 1, N_PSD_BINS + 1)).astype(int)
    return np.array([avg[idx[i]:idx[i+1]].mean()
                     for i in range(N_PSD_BINS)])


# ─────────────────────────────────────────────────────────────────────────────
# Variogram
# ─────────────────────────────────────────────────────────────────────────────

def mean_variogram(fields: np.ndarray, lag: int) -> float:
    """Mean semivariance at a given lag across N fields."""
    dh = fields[:, :, lag:] - fields[:, :, :-lag]
    dv = fields[:, lag:, :] - fields[:, :-lag, :]
    return float(0.5 * np.concatenate([dh.ravel(), dv.ravel()]).var()
                 + 0.5 * np.mean(np.concatenate([dh.ravel()**2, dv.ravel()**2])))

# Cleaner implementation matching evaluate.py exactly:
def mean_variogram(fields: np.ndarray, lag: int) -> float:  # noqa: F811
    vals = []
    for f in fields:
        dh = f[:, lag:] - f[:, :-lag]
        dv = f[lag:, :] - f[:-lag, :]
        vals.append(0.5 * np.mean(np.concatenate([dh.ravel(), dv.ravel()]) ** 2))
    return float(np.mean(vals))


# ─────────────────────────────────────────────────────────────────────────────
# MS-SSIM
# ─────────────────────────────────────────────────────────────────────────────

def compute_ms_ssim(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Compute MS-SSIM on the full batch via pytorch_msssim.
    pred / target: (N, H, W), float32.
    Normalises both to [0,1] using target range.
    """
    lo = float(target.min())
    hi = float(target.max())
    dr = hi - lo if hi > lo else 1.0
    p_n = np.clip((pred   - lo) / dr, 0, 1).astype(np.float32)
    t_n = np.clip((target - lo) / dr, 0, 1).astype(np.float32)
    pt = torch.from_numpy(t_n[:, None, :, :])
    pp = torch.from_numpy(p_n[:, None, :, :])
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        val = float(_pt_ms_ssim(pp, pt, data_range=1.0).item())
    return val


# ─────────────────────────────────────────────────────────────────────────────
# Histogram helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_bins(target_flat: np.ndarray, variable: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (pdf_edges, ccdf_thresholds) for a given target distribution.
    For precip, use log-spaced bins to handle heavy tail.
    """
    lo = float(np.percentile(target_flat, 1))
    hi = float(np.percentile(target_flat, 99))
    if hi <= lo:
        hi = lo + 1.0

    if variable == "precip":
        # Log-space captures the heavy tail better
        lo_log = np.log1p(max(lo, 0.0))
        hi_log = np.log1p(hi)
        pdf_edges = np.expm1(np.linspace(lo_log, hi_log, N_PDF_BINS + 1))
        pdf_edges[0] = max(0.0, lo)
    else:
        pdf_edges = np.linspace(lo, hi, N_PDF_BINS + 1)

    ccdf_thresholds = np.quantile(target_flat, np.linspace(0.02, 0.98, N_CCDF_BINS))
    return pdf_edges.astype(np.float32), ccdf_thresholds.astype(np.float32)


def pdf_values(flat: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(flat, bins=edges, density=True)
    return counts.astype(np.float64)


def ccdf_values(flat: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.array([float(np.mean(flat > t)) for t in thresholds])


def kl_js(target_flat: np.ndarray, pred_flat: np.ndarray,
           bins: np.ndarray) -> tuple[float, float]:
    eps = 1e-10
    p, _ = np.histogram(target_flat, bins=bins, density=True)
    q, _ = np.histogram(pred_flat,   bins=bins, density=True)
    p = p + eps; q = q + eps
    p /= p.sum(); q /= q.sum()
    m = 0.5 * (p + q)
    kl = float(np.sum(p * np.log(p / q)))
    js = float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))
    return kl, js


# ─────────────────────────────────────────────────────────────────────────────
# Core metric computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    pred_raw: np.ndarray,   # (N,H,W) or (K,N,H,W)
    target: np.ndarray,     # (N,H,W)
    variable: str,
    pdf_edges: np.ndarray,
    ccdf_thresholds: np.ndarray,
    sorted_by_time: bool = True,
) -> dict[str, float]:
    """
    Compute the full metric suite for one (model, scale, test_set, variable) combo.
    Returns a flat dict {metric_name: scalar}.
    """
    is_ensemble = (pred_raw.ndim == 4)
    if is_ensemble:
        # (K, N, H, W)
        pred_det = pred_raw.mean(axis=0)                          # ensemble mean  (N,H,W)
        pred_all = pred_raw.reshape(-1, *pred_raw.shape[2:])      # (K*N, H, W)
    else:
        pred_det = pred_raw
        pred_all = pred_raw

    N = target.shape[0]
    m: dict[str, float] = {}

    # ── Deterministic ─────────────────────────────────────────────────────
    err = pred_det - target                                       # (N, H, W)
    per_rmse = np.sqrt((err ** 2).mean(axis=(1, 2)))
    m["rmse"] = float(per_rmse.mean())
    m["bias"] = float(err.mean())

    t_flat  = target.ravel()
    p05_thr = float(np.percentile(t_flat, 5))
    p95_thr = float(np.percentile(t_flat, 95))

    mask_lo = target <= p05_thr
    mask_hi = target > p95_thr
    m["rmse_p05"] = float(np.sqrt((err[mask_lo] ** 2).mean())) if mask_lo.any() else np.nan
    m["rmse_p95"] = float(np.sqrt((err[mask_hi] ** 2).mean())) if mask_hi.any() else np.nan

    # ── MS-SSIM ──────────────────────────────────────────────────────────
    m["ms_ssim"] = compute_ms_ssim(pred_det, target)

    # ── Distributional ────────────────────────────────────────────────────
    pred_dist_flat = pred_all.ravel()

    kl, js = kl_js(t_flat, pred_dist_flat, pdf_edges)
    m["kl_divergence"] = kl
    m["js_divergence"] = js

    # PDF values at fixed bins
    pdf_pred = pdf_values(pred_dist_flat, pdf_edges)
    for i, v in enumerate(pdf_pred):
        m[f"pdf_bin_{i}"] = float(v)

    # CCDF values at fixed thresholds
    ccdf_pred = ccdf_values(pred_dist_flat, ccdf_thresholds)
    for i, v in enumerate(ccdf_pred):
        m[f"ccdf_thresh_{i}"] = float(v)

    # ── Structural ────────────────────────────────────────────────────────
    for li, lag in enumerate(VARIOGRAM_LAGS):
        m[f"variogram_lag_{li}"] = mean_variogram(pred_det, lag)

    psd = mean_radial_psd(pred_det)
    for bi, v in enumerate(psd):
        m[f"log_psd_bin_{bi}"] = float(np.log10(v + 1e-10))

    # ── Temporal ACF of spatial means (samples sorted by time) ───────────
    # spatial_means is a ~100-element series; ACF at sample lags 1..10
    spatial_means = pred_det.mean(axis=(1, 2))  # (N,)
    sm_c = spatial_means - spatial_means.mean()
    sm_var = sm_c.var()
    for li, lag in enumerate(TEMPORAL_LAGS):
        if lag < N and sm_var > 1e-12:
            cov = float(np.mean(sm_c[:-lag] * sm_c[lag:]))
            m[f"temporal_acf_lag_{li}"] = cov / sm_var
        else:
            m[f"temporal_acf_lag_{li}"] = np.nan

    return m


# ─────────────────────────────────────────────────────────────────────────────
# Target reference metrics (PDF, CCDF, variogram, PSD, temporal ACF of truth)
# ─────────────────────────────────────────────────────────────────────────────

def target_reference_metrics(
    target: np.ndarray,
    variable: str,
    pdf_edges: np.ndarray,
    ccdf_thresholds: np.ndarray,
) -> dict[str, float]:
    """Truth-side curves, stored as rows so every column can compare to them."""
    m: dict[str, float] = {}
    t_flat = target.ravel()

    pdf_tgt = pdf_values(t_flat, pdf_edges)
    for i, v in enumerate(pdf_tgt):
        m[f"target_pdf_bin_{i}"] = float(v)

    ccdf_tgt = ccdf_values(t_flat, ccdf_thresholds)
    for i, v in enumerate(ccdf_tgt):
        m[f"target_ccdf_thresh_{i}"] = float(v)

    for li, lag in enumerate(VARIOGRAM_LAGS):
        m[f"target_variogram_lag_{li}"] = mean_variogram(target, lag)

    psd = mean_radial_psd(target)
    for bi, v in enumerate(psd):
        m[f"target_log_psd_bin_{bi}"] = float(np.log10(v + 1e-10))

    N = target.shape[0]
    sm = target.mean(axis=(1, 2))
    sm_c = sm - sm.mean()
    sm_var = sm_c.var()
    for li, lag in enumerate(TEMPORAL_LAGS):
        if lag < N and sm_var > 1e-12:
            cov = float(np.mean(sm_c[:-lag] * sm_c[lag:]))
            m[f"target_temporal_acf_lag_{li}"] = cov / sm_var
        else:
            m[f"target_temporal_acf_lag_{li}"] = np.nan

    return m


# ─────────────────────────────────────────────────────────────────────────────
# Load helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_pred(model: str, variable: str, scale: int, test_set: str) -> np.ndarray | None:
    if model == "bicubic":
        path = REP_EVAL_DIR / "reference" / test_set / "bicubic" / variable / f"{scale}x.npy"
    else:
        path = REP_EVAL_DIR / "predictions" / test_set / model / variable / f"{scale}x.npy"
    if not path.exists():
        log.warning("missing: %s", path)
        return None
    arr = np.load(path)
    return arr.astype(np.float32)


def load_target(variable: str, test_set: str) -> np.ndarray | None:
    path = REP_EVAL_DIR / "reference" / test_set / "targets" / f"{variable}.npy"
    if not path.exists():
        log.warning("missing target: %s", path)
        return None
    return np.load(path).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta: dict = {
        "variogram_lags_px":       VARIOGRAM_LAGS,
        "temporal_acf_lags_samples": TEMPORAL_LAGS,
        "n_psd_bins":              N_PSD_BINS,
        "n_pdf_bins":              N_PDF_BINS,
        "n_ccdf_bins":             N_CCDF_BINS,
        "note_temporal_acf":       (
            "Lags are in units of representative samples (not physical time). "
            "Samples are sorted by their zarr index (temporal order) before computing ACF."
        ),
        "by_variable": {},
    }

    for variable in VARIABLES:
        log.info("═══ variable=%s ═══", variable)
        meta["by_variable"][variable] = {"by_test_set": {}}

        # Columns: {model}_{scale}x_{test_set}
        col_order = [
            f"{model}_{scale}x_{test_set}"
            for model    in MODELS
            for scale    in SCALES
            for test_set in TEST_SETS
        ]
        records: dict[str, dict[str, float]] = {}  # col_name → {metric: value}

        # Pre-compute bin edges per test_set (from target distribution)
        bins_by_ts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for test_set in TEST_SETS:
            tgt = load_target(variable, test_set)
            if tgt is None:
                continue
            edges, thresholds = make_bins(tgt.ravel(), variable)
            bins_by_ts[test_set] = (edges, thresholds)
            meta["by_variable"][variable]["by_test_set"][test_set] = {
                "pdf_bin_edges":    edges.tolist(),
                "ccdf_thresholds":  thresholds.tolist(),
            }

        # Reference rows (target curves) — same value in all model columns
        target_ref_rows: dict[str, float] = {}
        for test_set in TEST_SETS:
            if test_set not in bins_by_ts:
                continue
            tgt = load_target(variable, test_set)
            if tgt is None:
                continue
            edges, thresholds = bins_by_ts[test_set]
            ref_metrics = target_reference_metrics(tgt, variable, edges, thresholds)
            # Suffix metric names with the test_set so we can map them to columns later
            for k, v in ref_metrics.items():
                target_ref_rows[f"{k}__{test_set}"] = v

        # Compute model metrics
        for model in MODELS:
            for scale in SCALES:
                for test_set in TEST_SETS:
                    col = f"{model}_{scale}x_{test_set}"
                    log.info("  %s", col)

                    tgt = load_target(variable, test_set)
                    if tgt is None:
                        records[col] = {}
                        continue
                    pred = load_pred(model, variable, scale, test_set)
                    if pred is None:
                        records[col] = {}
                        continue

                    edges, thresholds = bins_by_ts[test_set]

                    m = compute_metrics(
                        pred, tgt, variable, edges, thresholds,
                        sorted_by_time=True,
                    )

                    # Inject the target reference rows (same value for every model/scale
                    # for this test_set, so any column can be used to read the ground truth)
                    for raw_k, v in target_ref_rows.items():
                        base_k, ts = raw_k.rsplit("__", 1)
                        if ts == test_set:
                            m[base_k] = v

                    records[col] = m

        # ── Build DataFrame ───────────────────────────────────────────────
        # All metric keys across all columns
        all_keys: list[str] = []
        seen: set[str] = set()
        # Enforce a deterministic row order
        ordered_prefixes = [
            "rmse", "rmse_p05", "rmse_p95", "bias",
            "kl_divergence", "js_divergence",
            *[f"pdf_bin_{i}"    for i in range(N_PDF_BINS)],
            *[f"ccdf_thresh_{i}" for i in range(N_CCDF_BINS)],
            "ms_ssim",
            *[f"variogram_lag_{i}" for i in range(len(VARIOGRAM_LAGS))],
            *[f"log_psd_bin_{i}" for i in range(N_PSD_BINS)],
            *[f"temporal_acf_lag_{i}" for i in range(len(TEMPORAL_LAGS))],
            # Target reference rows
            *[f"target_pdf_bin_{i}"    for i in range(N_PDF_BINS)],
            *[f"target_ccdf_thresh_{i}" for i in range(N_CCDF_BINS)],
            *[f"target_variogram_lag_{i}" for i in range(len(VARIOGRAM_LAGS))],
            *[f"target_log_psd_bin_{i}"   for i in range(N_PSD_BINS)],
            *[f"target_temporal_acf_lag_{i}" for i in range(len(TEMPORAL_LAGS))],
        ]
        for k in ordered_prefixes:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

        data = {col: {k: records.get(col, {}).get(k, np.nan)
                      for k in all_keys}
                for col in col_order}
        df = pd.DataFrame(data, index=all_keys)
        df.index.name = "metric"

        out_path = OUT_DIR / f"{variable}_metrics.csv"
        df.to_csv(out_path)
        log.info("saved → %s  (%d rows × %d cols)", out_path, len(df), len(df.columns))

    # Save meta
    meta_path = OUT_DIR / "meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("meta saved → %s", meta_path)

    log.info("Done.")


if __name__ == "__main__":
    main()
