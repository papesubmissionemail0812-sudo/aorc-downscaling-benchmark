#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.ticker import NullLocator
from tqdm import tqdm

from scripts.dataset import degrade_field_bicubic


DATASETS = {
    "Temperature": {"dir": "data/temperature", "var_name": "temperature", "short": "temp"},
    "Precipitation": {"dir": "data/precipitation", "var_name": "precipitation", "short": "precip"},
    "Humidity": {"dir": "data/humidity", "var_name": "humidity", "short": "humidity"},
}
SCALES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
# Physical-space floor (mm) before log1p: avoids all-NaN→0 ocean tiles and pathological all-zero frames.
PRECIP_PHYS_FLOOR_MM = 1e-4


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute SDRI via normalized residual variance.")
    p.add_argument("--n-samples", type=int, default=256, dest="n_samples")
    p.add_argument("--output-dir", default="results/recoverability", dest="output_dir")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sanity-check", action="store_true", dest="sanity_check")
    p.add_argument("--stats-path", default="processed/stats.json", dest="stats_path")
    p.add_argument(
        "--allow-dry-precip-frames",
        action="store_true",
        dest="allow_dry_precip",
        help="Disable precipitation wet-frame rejection (default rejects empty / all-dry tiles).",
    )
    return p.parse_args()


def _list_year_stores(dataset_dir: Path) -> list[Path]:
    stores = sorted(dataset_dir.glob("*.zarr"))
    if not stores:
        raise FileNotFoundError(f"No .zarr stores found in {dataset_dir}")
    return stores


def _open_var_array(store_path: Path, var_name: str):
    sp = Path(store_path)
    if (sp / ".zarray").exists():
        return zarr.open(str(sp), mode="r")
    grp = zarr.open_group(str(store_path), mode="r")
    if var_name in grp:
        return grp[var_name]
    raise KeyError(f"Variable '{var_name}' not found in {store_path}")


def _global_to_local_index(global_idx: int, lengths: list[int]) -> tuple[int, int]:
    running = 0
    for i, n in enumerate(lengths):
        if global_idx < running + n:
            return i, global_idx - running
        running += n
    raise IndexError(f"Global index out of range: {global_idx}")


def precip_frame_has_moisture(y_raw: np.ndarray) -> bool:
    """Reject frames that are effectively all dry (NaN-only, all-zero, or no measurable precip)."""
    y = np.asarray(y_raw, dtype=np.float64).ravel()
    finite = np.isfinite(y)
    if not finite.any():
        return False
    yf = y[finite]
    if yf.size == 0 or float(np.max(yf)) <= 0.0:
        return False
    # Require a small wet footprint and a non-trivial upper tail (mm-scale physical units).
    frac_wet = float(np.mean(yf > 1e-6))
    p95 = float(np.nanpercentile(yf, 95))
    mean_pos = float(np.mean(yf[yf > 0])) if np.any(yf > 0) else 0.0
    return frac_wet >= 1e-4 and p95 >= 1e-5 and mean_pos >= 1e-7


def load_samples(
    path: str | Path,
    var: str,
    n: int,
    seed: int,
    *,
    precip_wet_filter: bool | None = None,
) -> list[tuple[Path, int]]:
    dataset_dir = Path(path)
    stores = _list_year_stores(dataset_dir)
    arrays = [_open_var_array(s, var) for s in stores]
    lengths = [int(a.shape[0]) for a in arrays]
    total = int(np.sum(lengths))
    if total <= 0:
        raise RuntimeError(f"No samples found in {dataset_dir} for variable {var}")

    n_use = min(n, total)
    if n > total:
        print(f"[WARN] Requested {n} samples but only {total} available in {dataset_dir}; using {n_use}.")
    rng = np.random.default_rng(seed=seed)
    is_precip = "precip" in var.lower()
    if precip_wet_filter is None:
        precip_wet_filter = is_precip

    if not precip_wet_filter:
        chosen = np.sort(rng.choice(total, size=n_use, replace=False))
        out: list[tuple[Path, int]] = []
        for gidx in chosen:
            arr_i, local_i = _global_to_local_index(int(gidx), lengths)
            out.append((stores[arr_i], int(local_i)))
        return out

    cache: dict[Path, zarr.Array] = {}
    seen: set[tuple[str, int]] = set()
    out_w: list[tuple[Path, int]] = []
    max_tries = min(max(500_000, n_use * 8000), total * 30)
    tries = 0
    while len(out_w) < n_use and tries < max_tries:
        tries += 1
        gidx = int(rng.integers(0, total))
        arr_i, local_i = _global_to_local_index(gidx, lengths)
        st = stores[arr_i]
        key = (str(st.resolve()), local_i)
        if key in seen:
            continue
        if st not in cache:
            cache[st] = _open_var_array(st, var)
        raw = np.asarray(cache[st][local_i], dtype=np.float32)
        if not precip_frame_has_moisture(raw):
            continue
        seen.add(key)
        out_w.append((st, local_i))
    if len(out_w) < n_use:
        raise RuntimeError(
            f"Only found {len(out_w)} wet precipitation frames after {tries} tries "
            f"(need {n_use}). Relax data selection or use --allow-dry-precip-frames."
        )
    return out_w


def load_samples_array_store(
    store_path: Path,
    n: int,
    seed: int,
    *,
    precip_wet_filter: bool | None = None,
) -> list[tuple[Path, int]]:
    """Sample time indices from a single processed zarr array (shape T,H,W), e.g. processed/test_ood/temp.zarr."""
    arr = zarr.open(str(store_path), mode="r")
    total = int(arr.shape[0])
    if total <= 0:
        raise RuntimeError(f"No samples in {store_path}")

    n_use = min(n, total)
    if n > total:
        print(f"[WARN] Requested {n} samples but only {total} available in {store_path}; using {n_use}.")
    rng = np.random.default_rng(seed=seed)
    is_precip = "precip" in str(store_path).lower()
    if precip_wet_filter is None:
        precip_wet_filter = is_precip

    if not precip_wet_filter:
        chosen = np.sort(rng.choice(total, size=n_use, replace=False))
        return [(store_path, int(i)) for i in chosen]

    seen: set[int] = set()
    out_w: list[tuple[Path, int]] = []
    max_tries = min(max(500_000, n_use * 8000), total * 30)
    tries = 0
    while len(out_w) < n_use and tries < max_tries:
        tries += 1
        t = int(rng.integers(0, total))
        if t in seen:
            continue
        raw = np.asarray(arr[t], dtype=np.float32)
        if not precip_frame_has_moisture(raw):
            continue
        seen.add(t)
        out_w.append((store_path, t))
    if len(out_w) < n_use:
        raise RuntimeError(
            f"Only found {len(out_w)} wet precipitation frames after {tries} tries "
            f"(need {n_use}). Relax data selection or use --allow-dry-precip-frames."
        )
    return out_w


def load_stats(stats_path: Path) -> dict[str, dict[str, float]]:
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Stats file not found at {stats_path}. "
            "Please generate training stats first (expected processed/stats.json)."
        )
    with open(stats_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, dict[str, float]] = {}
    for key in ("temp", "humidity", "precip"):
        if key not in raw:
            raise KeyError(f"Missing '{key}' in stats file: {stats_path}")
        out[key] = {
            "mean": float(raw[key]["mean"]),
            "std": float(raw[key]["std"]) if float(raw[key]["std"]) > 1e-12 else 1.0,
        }
    return out


def make_lr_bicubic_safe(y: np.ndarray, scale: int, var_short: str) -> np.ndarray:
    if scale == 1:
        return y.astype(np.float32, copy=True)
    if scale >= min(y.shape):
        return np.full_like(y, float(np.mean(y)), dtype=np.float32)
    return degrade_field_bicubic(y, scale, var=var_short).astype(np.float32, copy=False)


def normalize_field(y: np.ndarray, var_short: str, stats: dict[str, dict[str, float]]) -> np.ndarray:
    x = np.asarray(y, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D frame, got {x.shape}")
    if x.shape != (512, 512):
        x = x[:512, :512]
    if np.isnan(x).any():
        if var_short == "precip":
            med = float(np.nanmedian(x))
            if not np.isfinite(med) or med < 0.0:
                med = 0.0
            x = np.where(np.isnan(x), med, x)
        else:
            x = np.nan_to_num(x, nan=float(np.nanmean(x)))
    if var_short == "precip":
        x = np.clip(x, 0.0, None)
        # Physical wet floor so log1p is not dominated by artificial all-zero oceans after NaN handling.
        x = np.maximum(x, np.float32(PRECIP_PHYS_FLOOR_MM))
        x = np.log1p(x)
    m = stats[var_short]["mean"]
    s = stats[var_short]["std"]
    return ((x - m) / s).astype(np.float32, copy=False)


def frame_to_model_space(
    y_raw: np.ndarray,
    var_short: str,
    stats: dict[str, dict[str, float]],
    *,
    already_normalized: bool,
) -> np.ndarray:
    """Disk patch to model input space. Processed split zarr is already z-scored in preprocess; do not re-normalize."""
    if already_normalized:
        x = np.asarray(y_raw, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D frame, got shape {x.shape}")
        if x.shape != (512, 512):
            x = x[:512, :512]
        return np.nan_to_num(x, nan=0.0).astype(np.float32, copy=False)
    return normalize_field(y_raw, var_short, stats)


def compute_var_stats(
    sample_refs: list[tuple[Path, int]],
    var_name: str,
    var_short: str,
    scales: list[int],
    stats: dict[str, dict[str, float]],
    *,
    already_normalized: bool = False,
) -> tuple[dict[int, float], float, dict[int, float]]:
    if not sample_refs:
        raise ValueError("No samples provided.")
    cache: dict[Path, zarr.Array] = {}
    var_y_sum = 0.0
    var_res_sum = {s: 0.0 for s in scales}

    for store, idx in tqdm(sample_refs, desc=f"{var_short} variance", leave=False):
        if store not in cache:
            cache[store] = _open_var_array(store, var_name)
        y_raw = np.asarray(cache[store][idx], dtype=np.float32)
        y_n = frame_to_model_space(y_raw, var_short, stats, already_normalized=already_normalized)
        y_centered = y_n - float(np.mean(y_n))
        var_y = float(np.mean(y_centered ** 2))
        var_y_sum += var_y
        for s in scales:
            x_s = make_lr_bicubic_safe(y_n, s, var_short)
            residual = y_n - x_s
            var_res_sum[s] += float(np.mean(residual ** 2))

    n = float(len(sample_refs))
    var_y_mean = var_y_sum / n
    var_res_mean = {s: var_res_sum[s] / n for s in scales}
    sdri = {s: float(np.clip(1.0 - (var_res_mean[s] / max(var_y_mean, 1e-12)), 0.0, 1.0)) for s in scales}
    return var_res_mean, var_y_mean, sdri


def compute_sanity_curves(scales: list[int]) -> dict[str, dict[str, list[float] | float]]:
    n = 512
    ii = np.arange(n)[:, None]
    jj = np.arange(n)[None, :]
    fields = {
        "Uniform": np.ones((n, n), dtype=np.float32),
        "Checkerboard": (((ii + jj) % 2) * 2 - 1).astype(np.float32),
        "White noise": np.random.default_rng(seed=0).standard_normal((n, n)).astype(np.float32),
    }
    out: dict[str, dict[str, list[float] | float]] = {}
    for name, y in fields.items():
        y_center = y - float(np.mean(y))
        var_y = float(np.mean(y_center ** 2))
        var_res: list[float] = []
        sdri: list[float] = []
        for s in scales:
            x_s = make_lr_bicubic_safe(y, s, var_short="temp")
            res = y - x_s
            vr = float(np.mean(res ** 2))
            var_res.append(vr)
            sdri.append(float(np.clip(1.0 - (vr / max(var_y, 1e-12)), 0.0, 1.0)))
        out[name] = {"Var_res": var_res, "Var_Y": var_y, "SDRI": sdri}
    return out


def plot_sdri(results: dict[str, dict[str, list[float] | float]], output_dir: Path, sanity_check: bool) -> None:
    x = np.asarray(SCALES, dtype=float)
    specs = [
        ("Temperature", "tab:blue", "o"),
        ("Precipitation", "tab:orange", "s"),
        ("Humidity", "tab:green", "^"),
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_axisbelow(True)
    ax.axhspan(0.7, 1.0, color="#d4edda", alpha=0.08, zorder=0)
    ax.axhspan(0.3, 0.7, color="#fff3cd", alpha=0.08, zorder=0)
    ax.axhspan(0.0, 0.3, color="#f8d7da", alpha=0.08, zorder=0)
    ax.text(1.01, 0.85, "Deterministic feasible", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8)
    ax.text(1.01, 0.50, "Transition", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8)
    ax.text(1.01, 0.15, "Generative necessary", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8)

    ann_scales = {4, 16, 64}
    for name, color, marker in specs:
        yvals = np.asarray(results[name]["SDRI"], dtype=float)  # type: ignore[index]
        ax.plot(x, yvals, color=color, marker=marker, linewidth=2, label=name)
        for i, s in enumerate(SCALES):
            if s not in ann_scales:
                continue
            v = float(yvals[i])
            if v < 0.03 or v > 0.97:
                continue
            ax.annotate(f"{v:.2f}", xy=(s, v), xytext=(0, 6), textcoords="offset points", fontsize=7, ha="center", va="bottom", color=color)

    if sanity_check:
        ax.plot(x, results["Uniform"]["SDRI"], "--", color="grey", linewidth=2, label="Uniform")  # type: ignore[index]
        ax.plot(x, results["Checkerboard"]["SDRI"], "--", color="black", linewidth=2, label="Checkerboard")  # type: ignore[index]
        ax.plot(x, results["White noise"]["SDRI"], "--", color="purple", linewidth=2, label="White noise")  # type: ignore[index]

    ax.axhline(0.0, color="grey", linestyle="--", linewidth=1)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1)
    ax.set_ylim(0.0, 1.02)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SCALES)
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Scaling factor")
    ax.set_ylabel("SDRI")
    ax.set_title("Scale-Dependent Recoverability Index")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_dir / "sdri_normalized.png", dpi=200)
    plt.close(fig)


def plot_residual_variance(results: dict[str, dict[str, list[float] | float]], output_dir: Path, sanity_check: bool) -> None:
    x = np.asarray(SCALES, dtype=float)
    specs = [
        ("Temperature", "tab:blue", "o"),
        ("Precipitation", "tab:orange", "s"),
        ("Humidity", "tab:green", "^"),
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, color, marker in specs:
        yvals = np.asarray(results[name]["Var_res"], dtype=float)  # type: ignore[index]
        ax.plot(x, yvals, color=color, marker=marker, linewidth=2, label=name)
    if sanity_check:
        ax.plot(x, results["Uniform"]["Var_res"], "--", color="grey", linewidth=2, label="Uniform")  # type: ignore[index]
        ax.plot(x, results["Checkerboard"]["Var_res"], "--", color="black", linewidth=2, label="Checkerboard")  # type: ignore[index]
        ax.plot(x, results["White noise"]["Var_res"], "--", color="purple", linewidth=2, label="White noise")  # type: ignore[index]

    ax.set_xscale("log", base=2)
    ax.set_xticks(SCALES)
    ax.set_xticklabels([str(s) for s in SCALES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Scaling factor")
    ax.set_ylabel("Var_res(s)")
    ax.set_title("Mean Residual Variance  E[||Y - X_s||^2]  (normalized units)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "sdri_residual_variance.png", dpi=200)
    plt.close(fig)


def _print_summary_table(results: dict[str, dict[str, list[float] | float]]) -> None:
    header = f"{'variable':<14} {'scale':>5} {'Var_res':>12} {'Var_Y':>12} {'SDRI':>10}"
    print(header)
    print("-" * len(header))
    for name in ("Temperature", "Precipitation", "Humidity"):
        var_y = float(results[name]["Var_Y"])  # type: ignore[index]
        var_res = results[name]["Var_res"]  # type: ignore[index]
        sdri = results[name]["SDRI"]  # type: ignore[index]
        for i, s in enumerate(SCALES):
            print(f"{name:<14} {s:>5d} {float(var_res[i]):>12.6f} {var_y:>12.6f} {float(sdri[i]):>10.6f}")


def _print_monotonicity(results: dict[str, dict[str, list[float] | float]]) -> None:
    print("\n[Monotonicity check: SDRI non-increasing]")
    for name in ("Temperature", "Precipitation", "Humidity"):
        vals = np.asarray(results[name]["SDRI"], dtype=float)  # type: ignore[index]
        ok = bool(np.all(np.diff(vals) <= 1e-10))
        print(f"{name}: {'PASS' if ok else 'FAIL'}")


def _print_sanity_s2(results: dict[str, dict[str, list[float] | float]], sanity: bool) -> None:
    if not sanity:
        return
    i2 = SCALES.index(2)
    u = float(results["Uniform"]["SDRI"][i2])  # type: ignore[index]
    c = float(results["Checkerboard"]["SDRI"][i2])  # type: ignore[index]
    w = float(results["White noise"]["SDRI"][i2])  # type: ignore[index]
    print("\n[Sanity checks at s=2]")
    print(f"Uniform SDRI(s=2): {u:.6f} (expected ~1.0)")
    print(f"Checkerboard SDRI(s=2): {c:.6f} (expected ~0.0)")
    print(f"White noise SDRI(s=2): {w:.6f} (expected low)")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = load_stats(Path(args.stats_path))
    results: dict[str, dict[str, list[float] | float]] = {}

    for i, (name, info) in enumerate(DATASETS.items()):
        refs = load_samples(
            info["dir"],
            info["var_name"],
            args.n_samples,
            args.seed + i,
            precip_wet_filter=(not args.allow_dry_precip) if info["short"] == "precip" else False,
        )
        var_res, var_y, sdri = compute_var_stats(
            refs,
            info["var_name"],
            info["short"],
            SCALES,
            stats,
        )
        results[name] = {
            "Var_res": [var_res[s] for s in SCALES],
            "Var_Y": var_y,
            "SDRI": [sdri[s] for s in SCALES],
        }

    if args.sanity_check:
        results.update(compute_sanity_curves(SCALES))

    plot_sdri(results, output_dir=output_dir, sanity_check=args.sanity_check)
    plot_residual_variance(results, output_dir=output_dir, sanity_check=args.sanity_check)
    _print_summary_table(results)
    _print_monotonicity(results)
    _print_sanity_s2(results, sanity=args.sanity_check)
    # Supplementary mechanistic figure remains in:
    # results/diagnostics/psd_overlay.png
    print(f"\nSaved figures to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
