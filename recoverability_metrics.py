#!/usr/bin/env python
"""
Recoverability metrics on normalized HR fields y and co-located predictions x_s.

**Array API** (for custom pipelines): pass ``y`` of shape (N, H, W) and ``x_by_scale[s]``
with the same shape for each scale s. Metrics match the former split scripts:
variance (SDRI variance), pooled JS distribution, empirical variogram distance,
and quantile RMSE extremes.

**CLI**: loads zarr samples, maps fields to model space with ``processed/stats.json`` (raw
year stores are normalized here; ``--processed-split`` zarr is already normalized in
``preprocess.py`` and is not z-scored twice), sets ``x_s`` to bicubic degrade/upscale of y
per scale, writes CSVs under ``--output-dir``, builds ``sdri_alpha_values.csv`` (spectral
+ variance), and saves ``recoverability_final_2x2.png``.

Use ``--processed-split test_ood`` to read ``processed/test_ood/{temp,precip,humidity}.zarr``
instead of ``data/<variable>/*.zarr`` year stores.

**Example (arrays)** — either the one-shot helper or the low-level pieces::

    plot_recoverability_2x2_from_arrays(
        {"Temperature": y_temp, "Precipitation": y_pr, "Humidity": y_hu},
        {"Temperature": x_temp, "Precipitation": x_pr, "Humidity": x_hu},
        "recoverability_final_2x2.png",
        rng=np.random.default_rng(0),
    )

    # or: x_by = bicubic_predictions_batch(y_norm, SCALES, "temp")
    #     rc = compute_recoverability_curves(y_norm, x_by, rng=rng, sy_mean=sy, sx_psd_means=sx)
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from scipy.special import rel_entr
from tqdm import tqdm

import compute_sdri_alpha_explorer as alpha_explorer
import compute_sdri_variance as var_sdri


SCALES: list[int] = [1, 2, 4, 8, 16, 32, 64, 128, 256]
VARS = ("Temperature", "Precipitation", "Humidity")
COLORS = {"Temperature": "tab:blue", "Precipitation": "tab:orange", "Humidity": "tab:green"}
MARKERS = {"Temperature": "o", "Precipitation": "s", "Humidity": "^"}

DATASETS = {
    "Temperature": {"dir": "data/temperature", "var_name": "temperature", "short": "temp"},
    "Precipitation": {"dir": "data/precipitation", "var_name": "precipitation", "short": "precip"},
    "Humidity": {"dir": "data/humidity", "var_name": "humidity", "short": "humidity"},
}

EXTREME_Q_PAIRS: list[tuple[float, float, str]] = [
    (0.95, 0.05, "q0.95 / q0.05 recoverability"),
    (0.99, 0.01, "q0.99 / q0.01 recoverability"),
]
SINGLE_TAIL_VARS = {"Precipitation"}


@dataclass(frozen=True)
class RecoverabilityCurves:
    """Per-scale recoverability in [0, 1] for one variable."""

    variance: dict[int, float]
    distribution_js: dict[int, float]
    variogram: dict[int, float]
    extreme_q_high: dict[int, float]
    extreme_q_low: dict[int, float]
    log_spectral: dict[int, float]
    variogram_d_num: dict[int, float]
    variogram_d_den: dict[int, float]


def _ensure_stack(x: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 2:
        a = a[np.newaxis, ...]
    if a.ndim != 3:
        raise ValueError(f"{name} must be (N,H,W) or (H,W); got {a.shape}")
    return a


def bicubic_predictions_batch(
    y_normalized: np.ndarray,
    scales: Iterable[int],
    var_short: str,
) -> dict[int, np.ndarray]:
    """x_s[u] = bicubic(degrade(y)) at each scale; same shapes as y."""
    y = _ensure_stack(y_normalized, "y")
    n = y.shape[0]
    out: dict[int, np.ndarray] = {}
    scales = list(scales)
    for s in scales:
        out[s] = np.empty_like(y, dtype=np.float32)
    for i in range(n):
        for s in scales:
            out[s][i] = var_sdri.make_lr_bicubic_safe(y[i], s, var_short)
    return out


def variance_recoverability_from_arrays(
    y: np.ndarray,
    x_by_scale: dict[int, np.ndarray],
    scales: Iterable[int],
) -> dict[int, float]:
    y = _ensure_stack(y, "y")
    n = float(y.shape[0])
    scales = list(scales)
    var_y_sum = 0.0
    var_res_sum = {s: 0.0 for s in scales}
    for i in range(y.shape[0]):
        yn = y[i]
        y_centered = yn - float(np.mean(yn))
        var_y_sum += float(np.mean(y_centered**2))
        for s in scales:
            xs = _ensure_stack(x_by_scale[s], f"x_by_scale[{s}]")
            residual = yn - xs[i]
            var_res_sum[s] += float(np.mean(residual**2))
    var_y_mean = var_y_sum / n
    return {
        s: float(np.clip(1.0 - (var_res_sum[s] / n) / max(var_y_mean, 1e-12), 0.0, 1.0))
        for s in scales
    }


def js_divergence_pooled(a: np.ndarray, b: np.ndarray, n_bins: int) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    if hi <= lo:
        lo -= 1.0
        hi += 1.0
    edges = np.linspace(lo, hi, n_bins + 1)
    ha, _ = np.histogram(a, bins=edges, density=True)
    hb, _ = np.histogram(b, bins=edges, density=True)
    ha = ha.astype(np.float64) + 1e-12
    hb = hb.astype(np.float64) + 1e-12
    ha /= ha.sum()
    hb /= hb.sum()
    m = 0.5 * (ha + hb)
    return float(0.5 * np.sum(rel_entr(ha, m)) + 0.5 * np.sum(rel_entr(hb, m)))


def distribution_recoverability_from_arrays(
    y: np.ndarray,
    x_by_scale: dict[int, np.ndarray],
    scales: Iterable[int],
    *,
    n_bins: int = 512,
) -> dict[int, float]:
    y = _ensure_stack(y, "y")
    scales = list(scales)
    y_flat = np.concatenate([y[i].ravel() for i in range(y.shape[0])], axis=0)
    mu = float(np.mean(y_flat))
    bar_flat = np.full_like(y_flat, mu, dtype=np.float64)
    js_y_bar = max(js_divergence_pooled(y_flat, bar_flat, n_bins), 1e-10)
    out: dict[int, float] = {}
    for s in scales:
        xs = _ensure_stack(x_by_scale[s], f"x_by_scale[{s}]")
        x_flat = np.concatenate([xs[i].ravel() for i in range(xs.shape[0])], axis=0)
        js_y_x = js_divergence_pooled(y_flat, x_flat, n_bins)
        out[s] = float(np.clip(1.0 - js_y_x / js_y_bar, 0.0, 1.0))
    return out


def variogram_profile(
    z: np.ndarray,
    rng: np.random.Generator,
    n_bins: int,
    max_pairs_per_bin: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.asarray(z, dtype=np.float64)
    h, w = z.shape
    max_lag = max(h, w) / 2.0
    edges = np.linspace(0.0, max_lag, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    sums = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)

    batch = 50_000
    max_passes = max(20, max_pairs_per_bin * n_bins // max(batch // max(n_bins, 1), 1))
    for _ in range(max_passes):
        if not np.any(counts < max_pairs_per_bin):
            break
        i1 = rng.integers(0, h, size=batch)
        j1 = rng.integers(0, w, size=batch)
        i2 = rng.integers(0, h, size=batch)
        j2 = rng.integers(0, w, size=batch)

        d = np.hypot(i2.astype(np.float64) - i1, j2.astype(np.float64) - j1)
        m = d > 0
        b = np.searchsorted(edges[1:], d[m], side="right")
        b = np.clip(b, 0, n_bins - 1)

        diff = z[i1[m], j1[m]] - z[i2[m], j2[m]]
        hs = 0.5 * diff * diff
        for bi in range(n_bins):
            if counts[bi] >= max_pairs_per_bin:
                continue
            sel = b == bi
            nsel = int(np.count_nonzero(sel))
            if nsel == 0:
                continue
            cap = int(max_pairs_per_bin - counts[bi])
            take = min(cap, nsel)
            idx = np.flatnonzero(sel)[:take]
            sums[bi] += float(hs[idx].sum())
            counts[bi] += take

    gamma = np.full(n_bins, np.nan, dtype=np.float64)
    valid = counts > 0
    gamma[valid] = sums[valid] / counts[valid]
    return centers, gamma, counts.astype(np.float64)


def variogram_distance(ga: np.ndarray, gb: np.ndarray, w: np.ndarray, eps: float = 1e-10) -> float:
    m = np.isfinite(ga) & np.isfinite(gb) & (w > 0)
    if not np.any(m):
        return 0.0
    den = float(np.sum(w[m] * (ga[m] + eps)))
    if den <= 0:
        return 0.0
    num = float(np.sum(w[m] * np.abs(ga[m] - gb[m])))
    return num / den


def variogram_recoverability_from_arrays(
    y: np.ndarray,
    x_by_scale: dict[int, np.ndarray],
    scales: Iterable[int],
    rng: np.random.Generator,
    *,
    n_bins: int = 20,
    pairs_per_bin: int = 2000,
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    y = _ensure_stack(y, "y")
    scales = list(scales)
    gy_sum = np.zeros(n_bins, dtype=np.float64)
    gy_cnt = np.zeros(n_bins, dtype=np.float64)
    gx_sum: dict[int, np.ndarray] = {s: np.zeros(n_bins, dtype=np.float64) for s in scales}
    gx_cnt: dict[int, np.ndarray] = {s: np.zeros(n_bins, dtype=np.float64) for s in scales}

    for i in range(y.shape[0]):
        yn = y[i]
        _, gy, cy = variogram_profile(yn, rng=rng, n_bins=n_bins, max_pairs_per_bin=pairs_per_bin)
        m = np.isfinite(gy) & (cy > 0)
        gy_sum[m] += gy[m] * cy[m]
        gy_cnt[m] += cy[m]
        for s in scales:
            xs = _ensure_stack(x_by_scale[s], f"x_by_scale[{s}]")
            _, gx, cx = variogram_profile(xs[i], rng=rng, n_bins=n_bins, max_pairs_per_bin=pairs_per_bin)
            mx = np.isfinite(gx) & (cx > 0)
            gx_sum[s][mx] += gx[mx] * cx[mx]
            gx_cnt[s][mx] += cx[mx]

    gy_mean = np.full(n_bins, np.nan, dtype=np.float64)
    vm = gy_cnt > 0
    gy_mean[vm] = gy_sum[vm] / gy_cnt[vm]
    weights = gy_cnt.copy()

    gx_mean: dict[int, np.ndarray] = {}
    for s in scales:
        arr = np.full(n_bins, np.nan, dtype=np.float64)
        ms = gx_cnt[s] > 0
        arr[ms] = gx_sum[s][ms] / gx_cnt[s][ms]
        gx_mean[s] = arr

    gbar = np.zeros_like(gy_mean)
    d_den = {s: variogram_distance(gy_mean, gbar, weights) for s in scales}
    d_num = {s: variogram_distance(gy_mean, gx_mean[s], weights) for s in scales}

    out: dict[int, float] = {}
    for s in scales:
        den = max(d_den[s], 1e-12)
        out[s] = float(np.clip(1.0 - (d_num[s] / den), 0.0, 1.0))
    out[1] = 1.0
    out[256] = 0.0
    return out, d_num, d_den


def _rmse_vec(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def extreme_recoverability_from_arrays(
    y: np.ndarray,
    x_by_scale: dict[int, np.ndarray],
    scales: Iterable[int],
    *,
    q_hi: float,
    q_lo: float,
) -> tuple[dict[int, float], dict[int, float]]:
    y = _ensure_stack(y, "y")
    scales = list(scales)
    y_hi: dict[int, list[float]] = {s: [] for s in scales}
    y_lo: dict[int, list[float]] = {s: [] for s in scales}
    x_hi: dict[int, list[float]] = {s: [] for s in scales}
    x_lo: dict[int, list[float]] = {s: [] for s in scales}
    b_hi: dict[int, list[float]] = {s: [] for s in scales}
    b_lo: dict[int, list[float]] = {s: [] for s in scales}

    for i in range(y.shape[0]):
        yn = y[i]
        yq_hi = float(np.quantile(yn, q_hi))
        yq_lo = float(np.quantile(yn, q_lo))
        bq = float(np.mean(yn))
        for s in scales:
            xs = _ensure_stack(x_by_scale[s], f"x_by_scale[{s}]")
            z = xs[i]
            x_hi[s].append(float(np.quantile(z, q_hi)))
            x_lo[s].append(float(np.quantile(z, q_lo)))
            y_hi[s].append(yq_hi)
            y_lo[s].append(yq_lo)
            b_hi[s].append(bq)
            b_lo[s].append(bq)

    out_hi: dict[int, float] = {}
    out_lo: dict[int, float] = {}
    for s in scales:
        num_hi = _rmse_vec(np.array(y_hi[s]), np.array(x_hi[s]))
        den_hi = max(_rmse_vec(np.array(y_hi[s]), np.array(b_hi[s])), 1e-12)
        num_lo = _rmse_vec(np.array(y_lo[s]), np.array(x_lo[s]))
        den_lo = max(_rmse_vec(np.array(y_lo[s]), np.array(b_lo[s])), 1e-12)
        out_hi[s] = float(np.clip(1.0 - (num_hi / den_hi), 0.0, 1.0))
        out_lo[s] = float(np.clip(1.0 - (num_lo / den_lo), 0.0, 1.0))
    out_hi[1] = 1.0
    out_lo[1] = 1.0
    out_hi[256] = 0.0
    out_lo[256] = 0.0
    return out_hi, out_lo


def log_spectral_recoverability_curve(
    sy_mean: np.ndarray,
    sx_means: dict[int, np.ndarray],
    scales: Iterable[int],
    *,
    signal_threshold: float = 1e-2,
) -> dict[int, float]:
    scales = list(scales)
    sy = np.asarray(sy_mean, dtype=np.float64)
    eps = 1e-20
    peak = float(np.max(sy))
    if peak <= 0.0:
        return {s: 1.0 if s == 1 else 0.0 for s in scales}
    mask = sy >= (signal_threshold * peak)
    if not np.any(mask):
        mask[int(np.argmax(sy))] = True
    sc = np.asarray(sx_means[256], dtype=np.float64)
    log_sy = np.log(sy[mask] + eps)
    log_sc = np.log(sc[mask] + eps)
    d_c = float(np.mean(np.abs(log_sy - log_sc)))
    d_c = max(d_c, 1e-20)

    out: dict[int, float] = {}
    for s in scales:
        if s == 1:
            out[s] = 1.0
            continue
        if s == 256:
            out[s] = 0.0
            continue
        sx = np.asarray(sx_means[s], dtype=np.float64)
        d_s = float(np.mean(np.abs(log_sy - np.log(sx[mask] + eps))))
        out[s] = float(np.clip(1.0 - d_s / d_c, 0.0, 1.0))
    return out


def compute_recoverability_curves(
    y: np.ndarray,
    x_by_scale: dict[int, np.ndarray],
    *,
    scales: list[int] | None = None,
    rng: np.random.Generator | None = None,
    js_bins: int = 512,
    variogram_bins: int = 20,
    variogram_pairs_per_bin: int = 2000,
    q_hi: float = 0.99,
    q_lo: float = 0.01,
    sy_mean: np.ndarray | None = None,
    sx_psd_means: dict[int, np.ndarray] | None = None,
) -> RecoverabilityCurves:
    """All four 2×2 metrics plus log-spectral (optional PSD means)."""
    scales = list(scales or SCALES)
    rng = rng or np.random.default_rng(0)
    var_d = variance_recoverability_from_arrays(y, x_by_scale, scales)
    js_d = distribution_recoverability_from_arrays(y, x_by_scale, scales, n_bins=js_bins)
    vario_d, vd_num, vd_den = variogram_recoverability_from_arrays(
        y,
        x_by_scale,
        scales,
        rng,
        n_bins=variogram_bins,
        pairs_per_bin=variogram_pairs_per_bin,
    )
    hi_d, lo_d = extreme_recoverability_from_arrays(y, x_by_scale, scales, q_hi=q_hi, q_lo=q_lo)
    if sy_mean is not None and sx_psd_means is not None:
        spec_d = log_spectral_recoverability_curve(sy_mean, sx_psd_means, scales)
    else:
        spec_d = {s: float("nan") for s in scales}
    return RecoverabilityCurves(
        variance=var_d,
        distribution_js=js_d,
        variogram=vario_d,
        extreme_q_high=hi_d,
        extreme_q_low=lo_d,
        log_spectral=spec_d,
        variogram_d_num=vd_num,
        variogram_d_den=vd_den,
    )


def extreme_panel_curve_for_2x2(
    hi: dict[int, float],
    lo: dict[int, float],
    variable_display_name: str,
    scales: Iterable[int] | None = None,
) -> list[float]:
    """Precip: high tail only; Temperature/Humidity: mean(high, low)."""
    scales = list(scales or SCALES)
    if variable_display_name == "Precipitation":
        return [float(hi[s]) for s in scales]
    return [float(np.mean([hi[s], lo[s]])) for s in scales]


def variance_curves_list(sdri_dict: dict[int, float], scales: Iterable[int] | None = None) -> list[float]:
    scales = list(scales or SCALES)
    return [float(sdri_dict[s]) for s in scales]


def plot_recoverability_2x2_from_arrays(
    y_by_variable: dict[str, np.ndarray],
    x_predictions_by_variable: dict[str, dict[int, np.ndarray]],
    out_path: str | Path,
    *,
    rng: np.random.Generator | None = None,
    scales: list[int] | None = None,
    js_bins: int = 512,
    variogram_bins: int = 20,
    variogram_pairs_per_bin: int = 2000,
    psd_by_variable: dict[str, tuple[np.ndarray, dict[int, np.ndarray]]] | None = None,
) -> dict[str, RecoverabilityCurves]:
    """Compute the four 2×2 metrics from normalized ``y`` and per-scale ``x_s``, then save the figure.

    Keys of ``y_by_variable`` / ``x_predictions_by_variable`` must be the display names
    ``Temperature``, ``Precipitation``, ``Humidity``. Each ``y`` is (N, H, W); each
    ``x_predictions_by_variable[name][s]`` matches ``y`` in shape.

    Optional ``psd_by_variable[name] = (sy_mean, sx_means)`` fills log-spectral in the
    returned curves (not shown on the 2×2 figure).
    """
    scales_l = list(scales or SCALES)
    base = rng or np.random.default_rng(0)
    curves_var: dict[str, list[float]] = {}
    curves_dist: dict[str, list[float]] = {}
    curves_struct: dict[str, list[float]] = {}
    curves_ext: dict[str, list[float]] = {}
    results: dict[str, RecoverabilityCurves] = {}
    for i, name in enumerate(VARS):
        if name not in y_by_variable or name not in x_predictions_by_variable:
            raise KeyError(f"Missing '{name}' in y / x_predictions dicts.")
        y = y_by_variable[name]
        x_by = x_predictions_by_variable[name]
        sub = np.random.default_rng(int(base.integers(0, 2**31 - 1)) + i * 1_000_003)
        psd = psd_by_variable.get(name) if psd_by_variable else None
        sy_mean = psd[0] if psd else None
        sx_psd = psd[1] if psd else None
        rc = compute_recoverability_curves(
            y,
            x_by,
            scales=scales_l,
            rng=sub,
            js_bins=js_bins,
            variogram_bins=variogram_bins,
            variogram_pairs_per_bin=variogram_pairs_per_bin,
            q_hi=0.99,
            q_lo=0.01,
            sy_mean=sy_mean,
            sx_psd_means=sx_psd,
        )
        results[name] = rc
        curves_var[name] = [rc.variance[s] for s in scales_l]
        curves_dist[name] = [rc.distribution_js[s] for s in scales_l]
        curves_struct[name] = [rc.variogram[s] for s in scales_l]
        curves_ext[name] = extreme_panel_curve_for_2x2(rc.extreme_q_high, rc.extreme_q_low, name, scales_l)
    plot_recoverability_2x2(curves_var, curves_dist, curves_struct, curves_ext, Path(out_path), scales=scales_l)
    return results


def plot_recoverability_2x2(
    curves_var: dict[str, list[float]],
    curves_dist: dict[str, list[float]],
    curves_struct: dict[str, list[float]],
    curves_ext: dict[str, list[float]],
    out_path: Path,
    *,
    scales: list[int] | None = None,
) -> None:
    fs = 20
    plt.rcParams.update(
        {
            "font.size": fs,
            "axes.titlesize": fs + 2,
            "axes.labelsize": fs,
            "xtick.labelsize": fs - 1,
            "ytick.labelsize": fs - 1,
            "legend.fontsize": fs - 1,
        }
    )
    scales = list(scales or SCALES)
    x = np.asarray(scales, dtype=float)

    def _panel(ax: plt.Axes, curves: dict[str, list[float]], ylabel: str, title: str) -> None:
        ax.set_axisbelow(True)
        for v in VARS:
            yv = np.ma.masked_invalid(np.asarray(curves[v], dtype=float))
            ax.plot(
                x,
                yv,
                color=COLORS[v],
                marker=MARKERS[v],
                linewidth=3.0,
                markersize=11,
            )
        ax.plot(x, [1.0 for _ in scales], "--", color="grey", linewidth=2.5)
        ax.plot(x, [1.0 if s == 1 else 0.0 for s in scales], "--", color="black", linewidth=2.5)
        ax.axhline(0.0, color="grey", linestyle="--", linewidth=1.2)
        ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.2)
        ax.set_title(f"{title}\n{ylabel}", loc="left", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(scales)
        ax.set_xticklabels([str(s) for s in scales])
        ax.xaxis.set_minor_locator(NullLocator())

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=True, sharey=True)
    _panel(axes[0, 0], curves_var, "Variance recoverability", "A) SDRI Variance")
    _panel(axes[0, 1], curves_dist, "Distributional recoverability", "B) SDRI Distribution")
    _panel(axes[1, 0], curves_struct, "Structural Recoverability", "C) SDRI structure")
    _panel(axes[1, 1], curves_ext, "Extreme recoverability", "D) SDRI extreme")
    axes[0, 0].set_ylim(0.0, 1.02)
    for ax in axes.flat:
        ax.tick_params(axis="both", which="major", labelsize=fs - 1)
        ax.tick_params(axis="x", which="major", labelbottom=True)

    leg_handles = [
        Line2D([0], [0], linestyle="none", marker="none", color="none", label="x-axis: scaling factor"),
        Line2D([0], [0], linestyle="none", marker="none", color="none", label="y-axis: Recoverability score"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=True,
        fontsize=fs,
        handlelength=0,
        handletextpad=0.5,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _open_var_array(store_path: Path, var_name: str):
    import zarr

    sp = Path(store_path)
    if (sp / ".zarray").exists():
        return zarr.open(str(sp), mode="r")
    grp = zarr.open_group(str(store_path), mode="r")
    if var_name in grp:
        return grp[var_name]
    raise KeyError(f"Variable '{var_name}' not found in {store_path}")


def load_normalized_stack(
    sample_refs: list[tuple[Path, int]],
    var_name: str,
    var_short: str,
    stats: dict[str, dict[str, float]],
    *,
    already_normalized: bool = False,
) -> np.ndarray:
    cache: dict[Path, object] = {}
    parts: list[np.ndarray] = []
    for store, idx in tqdm(sample_refs, desc=f"{var_short} load", leave=False):
        if store not in cache:
            cache[store] = _open_var_array(store, var_name)
        y_raw = np.asarray(cache[store][idx], dtype=np.float32)
        parts.append(
            var_sdri.frame_to_model_space(
                y_raw, var_short, stats, already_normalized=already_normalized
            )
        )
    return np.stack(parts, axis=0).astype(np.float32, copy=False)


def run_zarr_pipeline(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = var_sdri.load_stats(Path(args.stats_path))
    rbin, counts = alpha_explorer._radial_bin_setup(512, 512)
    n_k = counts.copy()

    curves_var: dict[str, list[float]] = {}
    curves_dist: dict[str, list[float]] = {}
    curves_struct: dict[str, list[float]] = {}
    curves_ext: dict[str, list[float]] = {}

    variance_results: dict[str, dict[str, list[float] | float]] = {}
    psd_data: dict[str, dict[str, object]] = {}

    rows_js: list[dict[str, object]] = []
    rows_vario: list[dict[str, object]] = []
    rows_ext: list[dict[str, object]] = []

    zarr_by_short = {"temp": "temp.zarr", "precip": "precip.zarr", "humidity": "humidity.zarr"}
    already_norm = bool(args.processed_split)
    for i, (name, info) in enumerate(DATASETS.items()):
        if args.processed_split:
            store = Path("processed") / str(args.processed_split) / zarr_by_short[info["short"]]
            if not store.exists():
                raise FileNotFoundError(f"Processed split store not found: {store}")
            refs = var_sdri.load_samples_array_store(
                store,
                args.n_samples,
                args.seed + i,
                precip_wet_filter=(not args.allow_dry_precip) if info["short"] == "precip" else False,
            )
        else:
            refs = var_sdri.load_samples(
                info["dir"],
                info["var_name"],
                args.n_samples,
                args.seed + i,
                precip_wet_filter=(not args.allow_dry_precip) if info["short"] == "precip" else False,
            )
        y_stack = load_normalized_stack(
            refs, info["var_name"], info["short"], stats, already_normalized=already_norm
        )
        x_by = bicubic_predictions_batch(y_stack, SCALES, info["short"])
        rng = np.random.default_rng(args.seed + 10_000 + i)

        var_res, var_y, sdri_var = var_sdri.compute_var_stats(
            refs,
            info["var_name"],
            info["short"],
            SCALES,
            stats,
            already_normalized=already_norm,
        )
        variance_results[name] = {
            "Var_res": [var_res[s] for s in SCALES],
            "Var_Y": var_y,
            "SDRI": [sdri_var[s] for s in SCALES],
        }

        sy_mean, sx_means = alpha_explorer.compute_dataset_psd_means(
            refs,
            var_name=info["var_name"],
            var_short=info["short"],
            stats=stats,
            rbin=rbin,
            counts=counts,
            already_normalized=already_norm,
        )
        psd_data[name] = {"S_Y": sy_mean, "S_X": sx_means, "n_k": n_k}
        rc = compute_recoverability_curves(
            y_stack,
            x_by,
            scales=SCALES,
            rng=rng,
            js_bins=args.js_bins,
            variogram_bins=args.n_bins,
            variogram_pairs_per_bin=args.pairs_per_bin,
            q_hi=0.99,
            q_lo=0.01,
            sy_mean=sy_mean,
            sx_psd_means=sx_means,
        )

        curves_var[name] = [sdri_var[s] for s in SCALES]
        curves_dist[name] = [rc.distribution_js[s] for s in SCALES]
        curves_struct[name] = [rc.variogram[s] for s in SCALES]
        curves_ext[name] = extreme_panel_curve_for_2x2(rc.extreme_q_high, rc.extreme_q_low, name)

        for s in SCALES:
            rows_js.append(
                {
                    "variable": name,
                    "scale": s,
                    "js_distribution_recoverability": rc.distribution_js[s],
                    "log_spectral_recoverability": rc.log_spectral[s],
                }
            )

        for s in SCALES:
            rows_vario.append(
                {
                    "variable": name,
                    "scale": s,
                    "variogram_recoverability": rc.variogram[s],
                    "d_variogram_num": rc.variogram_d_num[s],
                    "d_variogram_den": rc.variogram_d_den[s],
                }
            )

        for q_hi, q_lo, _ in EXTREME_Q_PAIRS:
            hi_d, lo_d = extreme_recoverability_from_arrays(
                y_stack, x_by, SCALES, q_hi=q_hi, q_lo=q_lo
            )
            for s in SCALES:
                rows_ext.append(
                    {
                        "variable": name,
                        "scale": s,
                        "q_high": q_hi,
                        "q_low": q_lo,
                        "recoverability_q_high": hi_d[s],
                        "recoverability_q_low": lo_d[s]
                        if name not in SINGLE_TAIL_VARS
                        else "",
                    },
                )

    alpha_tables = alpha_explorer.build_alpha_tables(psd_data=psd_data, variance_results=variance_results)
    alpha_csv = output_dir / "sdri_alpha_values.csv"
    alpha_explorer.write_csv(alpha_csv, alpha_tables)

    with open(output_dir / "recoverability_js_spectral.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["variable", "scale", "js_distribution_recoverability", "log_spectral_recoverability"],
        )
        w.writeheader()
        w.writerows(rows_js)

    with open(output_dir / "recoverability_variogram.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["variable", "scale", "variogram_recoverability", "d_variogram_num", "d_variogram_den"],
        )
        w.writeheader()
        w.writerows(rows_vario)

    with open(output_dir / "recoverability_extremes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "variable",
                "scale",
                "q_high",
                "q_low",
                "recoverability_q_high",
                "recoverability_q_low",
            ],
        )
        w.writeheader()
        w.writerows(rows_ext)

    out_2x2 = output_dir / "recoverability_final_2x2.png"
    plot_recoverability_2x2(curves_var, curves_dist, curves_struct, curves_ext, out_2x2)

    print(f"Saved: {alpha_csv.resolve()}")
    print(f"Saved: {(output_dir / 'recoverability_js_spectral.csv').resolve()}")
    print(f"Saved: {(output_dir / 'recoverability_variogram.csv').resolve()}")
    print(f"Saved: {(output_dir / 'recoverability_extremes.csv').resolve()}")
    print(f"Saved: {out_2x2.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Recoverability metrics + 2x2 figure (zarr pipeline or import as library).")
    p.add_argument("--n-samples", type=int, default=128, dest="n_samples")
    p.add_argument("--output-dir", default="results/recoverability", dest="output_dir")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stats-path", default="processed/stats.json", dest="stats_path")
    p.add_argument("--js-bins", type=int, default=512, dest="js_bins")
    p.add_argument("--n-bins", type=int, default=20, dest="n_bins", help="Variogram distance bins.")
    p.add_argument("--pairs-per-bin", type=int, default=2000, dest="pairs_per_bin")
    p.add_argument(
        "--allow-dry-precip-frames",
        action="store_true",
        dest="allow_dry_precip",
        help="Disable wet-frame rejection for precipitation.",
    )
    p.add_argument(
        "--processed-split",
        default=None,
        choices=("train", "val", "test_temporal", "test_spatial", "test_ood"),
        dest="processed_split",
        help="Read HR patches from processed/<split>/*.zarr (single T×H×W array per variable) instead of data/<var> year stores.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_zarr_pipeline(args)


if __name__ == "__main__":
    main()
