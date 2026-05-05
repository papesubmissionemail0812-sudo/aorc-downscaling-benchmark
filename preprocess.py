#!/usr/bin/env python
"""
preprocess.py – AORC super-resolution downscaling preprocessing pipeline.

Stores only the normalised HR ground-truth patch (y) for each split.
All derived fields (x, y_hat, residual) are computed on-the-fly in the
DataLoader (see dataset.py).

Output structure
----------------
    processed/
    ├── stats.json               ← per-variable {mean, std} of y_train
    ├── train/
    │   ├── precip.zarr          ← (N_patches,  512, 512)  float32
    │   ├── humidity.zarr
    │   └── temp.zarr
    ├── val/
    │   ├── precip.zarr          ← (N_timesteps, 512, 512) float32
    │   └── ...
    ├── test_temporal/
    ├── test_spatial/
    └── test_ood/

Usage
-----
    python scripts/preprocess.py
    python scripts/preprocess.py --dry-run        # first 5 ts → processed_dryrun/
    python scripts/preprocess.py --overwrite      # re-create existing zarr arrays
    python scripts/preprocess.py --verify-only    # skip processing, run verify only
    python scripts/preprocess.py --output-dir /path/to/out
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import zarr
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[1]

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
CONFIG: dict = {
    "data_root":  str(_REPO_ROOT / "data"),
    "output_dir": str(_REPO_ROOT / "processed"),
    "var_dir_map": {
        "precip":   "precipitation",
        "humidity": "humidity",
        "temp":     "temperature",
    },
    "var_name_map": {
        "precip":   "precipitation",
        "humidity": "humidity",
        "temp":     "temperature",
    },
    "variables": ["precip", "humidity", "temp"],
    "patch_size": 512,
    "n_patches_per_timestep": 4,
    "nan_threshold": 0.05,
    "buffer": 100,
    # Training patch sampling: left half minus 100-col buffer → cols [:692]
    "train_row_limit": 1296,
    "train_col_limit": 692,
    "time_splits": {
        "train":         ("2021-01-01", "2022-12-31"),
        "val":           ("2023-01-01", "2023-12-31"),
        "test_temporal": ("2024-01-01", "2024-12-31"),
        "test_spatial":  ("2021-01-01", "2022-12-31"),
        "test_ood":      ("2024-01-01", "2024-12-31"),
    },
    "split_configs": {
        "train":         {"region": "sw", "sampler": True},
        "val":           {"region": "sw", "sampler": False},
        "test_temporal": {"region": "sw", "sampler": False},
        "test_spatial":  {"region": "ne", "sampler": False},
        "test_ood":      {"region": "ne", "sampler": False},
    },
    "zarr_chunk_sample": 32,
}


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run",     action="store_true",
                   help="Process only first 5 timesteps → processed_dryrun/")
    p.add_argument("--overwrite",   action="store_true",
                   help="Overwrite existing zarr arrays")
    p.add_argument("--verify-only", action="store_true",
                   help="Skip processing; only run verify_outputs()")
    p.add_argument("--output-dir",  default=None)
    p.add_argument("--data-root",   default=None)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "preprocess.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[
            logging.FileHandler(log_path, mode="a"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info("Log → %s", log_path)


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (year-by-year to avoid materialising multi-year concatenations)
# ─────────────────────────────────────────────────────────────────────────────
def _years_in_range(t_start: str, t_end: str) -> list[int]:
    return list(range(int(t_start[:4]), int(t_end[:4]) + 1))


def iter_frames(
    cfg: dict, var: str, t_start: str, t_end: str, dry_run: bool
):
    """Yield one float32 2-D frame per timestep, one zarr file at a time."""
    data_root = Path(cfg["data_root"])
    var_dir   = cfg["var_dir_map"][var]
    var_name  = cfg["var_name_map"][var]
    count = 0
    for yr in _years_in_range(t_start, t_end):
        path = data_root / var_dir / f"{yr}.zarr"
        if not path.exists():
            raise FileNotFoundError(f"Zarr store not found: {path}")
        da = xr.open_zarr(str(path), consolidated=True)[var_name]
        da = da.sel(time=slice(t_start, t_end))
        for i in range(da.sizes["time"]):
            yield da.isel(time=i).values.astype(np.float32)
            count += 1
            if dry_run and count >= 5:
                return


def count_split_timesteps(cfg: dict, split_name: str, dry_run: bool) -> int:
    """Count timesteps for a split without materialising any data."""
    t_start, t_end = cfg["time_splits"][split_name]
    var       = cfg["variables"][0]
    data_root = Path(cfg["data_root"])
    var_dir   = cfg["var_dir_map"][var]
    var_name  = cfg["var_name_map"][var]
    total = 0
    for yr in _years_in_range(t_start, t_end):
        path = data_root / var_dir / f"{yr}.zarr"
        da   = xr.open_zarr(str(path), consolidated=True)[var_name]
        total += da.sel(time=slice(t_start, t_end)).sizes["time"]
    return min(total, 5) if dry_run else total


# ─────────────────────────────────────────────────────────────────────────────
# NAN FILLING
# ─────────────────────────────────────────────────────────────────────────────
def fill_nans(arr: np.ndarray, var: str) -> np.ndarray:
    if not np.any(np.isnan(arr)):
        return arr
    arr = arr.copy()
    if var == "precip":
        arr[np.isnan(arr)] = 0.0
    else:
        arr[np.isnan(arr)] = float(np.nanmean(arr))
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# SPATIAL REGION EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
def get_fixed_patch(arr2d: np.ndarray, region: str, ps: int = 512) -> np.ndarray:
    return arr2d[:ps, :ps] if region == "sw" else arr2d[-ps:, -ps:]


# ─────────────────────────────────────────────────────────────────────────────
# NON-OVERLAPPING PATCH SAMPLER  (training only)
# ─────────────────────────────────────────────────────────────────────────────
def _boxes_overlap(r1: int, c1: int, r2: int, c2: int, ps: int) -> bool:
    return not (
        r1 + ps <= r2 or r2 + ps <= r1 or
        c1 + ps <= c2 or c2 + ps <= c1
    )


def sample_train_patches(
    arr2d: np.ndarray, cfg: dict, rng: np.random.Generator
) -> list[tuple[int, int]]:
    ps         = cfg["patch_size"]
    max_r      = cfg["train_row_limit"] - ps
    max_c      = cfg["train_col_limit"] - ps
    n_target   = cfg["n_patches_per_timestep"]
    nan_thresh = cfg["nan_threshold"]
    accepted: list[tuple[int, int]] = []
    for _ in range(100):
        if len(accepted) >= n_target:
            break
        r = int(rng.integers(0, max_r + 1))
        c = int(rng.integers(0, max_c + 1))
        patch = arr2d[r : r + ps, c : c + ps]
        if np.mean(np.isnan(patch)) > nan_thresh:
            continue
        if any(_boxes_overlap(r, c, ar, ac, ps) for ar, ac in accepted):
            continue
        accepted.append((r, c))
    return accepted


# ─────────────────────────────────────────────────────────────────────────────
# RUNNING STATISTICS  (vectorised Chan's parallel formula)
# ─────────────────────────────────────────────────────────────────────────────
class RunningStats:
    __slots__ = ("n", "mean", "M2")

    def __init__(self) -> None:
        self.n:    int   = 0
        self.mean: float = 0.0
        self.M2:   float = 0.0

    def update(self, values: np.ndarray) -> None:
        flat = values.ravel().astype(np.float64)
        flat = flat[np.isfinite(flat)]
        if flat.size == 0:
            return
        n_b   = flat.size
        mu_b  = float(np.mean(flat))
        ssd_b = float(np.sum((flat - mu_b) ** 2))
        if self.n == 0:
            self.n    = n_b
            self.mean = mu_b
            self.M2   = ssd_b
        else:
            n_total   = self.n + n_b
            delta     = mu_b - self.mean
            self.mean = (self.n * self.mean + n_b * mu_b) / n_total
            self.M2  += ssd_b + delta ** 2 * self.n * n_b / n_total
            self.n    = n_total

    def finalize(self) -> tuple[float, float]:
        std = float(np.sqrt(self.M2 / self.n)) if self.n >= 2 else 0.0
        return float(self.mean), std


# ─────────────────────────────────────────────────────────────────────────────
# NORMALIZATION
# ─────────────────────────────────────────────────────────────────────────────
def normalize_patch(patch: np.ndarray, var: str, stats: dict) -> np.ndarray:
    """Normalise a single (H, W) patch for disk storage."""
    p = np.log1p(patch) if var == "precip" else patch
    s = stats[var]["std"] if stats[var]["std"] > 1e-10 else 1.0
    return ((p - stats[var]["mean"]) / s).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# ZARR I/O HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _zarr_exists(path: Path) -> bool:
    return (path / ".zarray").exists()


def open_zarr_writer(
    path: Path, chunk: int, overwrite: bool
) -> zarr.Array | None:
    """Open a (0, 512, 512) zarr array for incremental appending."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if _zarr_exists(path):
        if overwrite:
            shutil.rmtree(path)
            logging.info("Overwriting %s", path)
        else:
            logging.warning("Skipping existing %s  (use --overwrite to force)", path)
            return None
    return zarr.open_array(
        str(path), mode="w",
        shape=(0, 512, 512),
        chunks=(chunk, 512, 512),
        dtype=np.float32,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PASS 1 – compute normalisation statistics from training data only
# ─────────────────────────────────────────────────────────────────────────────
def compute_train_stats(cfg: dict, dry_run: bool) -> dict:
    rng     = np.random.default_rng(42)
    t_start, t_end = cfg["time_splits"]["train"]
    n_times = count_split_timesteps(cfg, "train", dry_run)
    acc     = {var: RunningStats() for var in cfg["variables"]}

    logging.info("Stats pass: %d training timesteps", n_times)

    var_iters = {
        var: iter_frames(cfg, var, t_start, t_end, dry_run)
        for var in cfg["variables"]
    }
    log_every = max(1, n_times // 20)
    for ti in tqdm(range(n_times), desc="Stats pass", unit="ts"):
        for var in cfg["variables"]:
            frame   = fill_nans(next(var_iters[var]), var)
            corners = sample_train_patches(frame, cfg, rng)
            for r, c in corners:
                patch = frame[r : r + cfg["patch_size"], c : c + cfg["patch_size"]]
                acc[var].update(np.log1p(patch) if var == "precip" else patch)
        if (ti + 1) % log_every == 0:
            logging.info("  Stats pass progress: %d / %d (%.0f%%)",
                         ti + 1, n_times, 100 * (ti + 1) / n_times)

    stats: dict = {}
    for var, rs in acc.items():
        mean, std = rs.finalize()
        stats[var] = {"mean": mean, "std": std}
        logging.info("  %s  mean=%.4f  std=%.4f", var, mean, std)
    return stats


# ─────────────────────────────────────────────────────────────────────────────
# PASS 2 – write normalised y patches for every split
# ─────────────────────────────────────────────────────────────────────────────
def write_split(
    split_name: str,
    cfg:        dict,
    stats:      dict,
    output_dir: Path,
    overwrite:  bool,
    dry_run:    bool,
) -> None:
    scfg    = cfg["split_configs"][split_name]
    region  = scfg["region"]
    sampler = scfg["sampler"]
    t_start, t_end = cfg["time_splits"][split_name]
    ps      = cfg["patch_size"]
    chunk   = cfg["zarr_chunk_sample"]
    rng     = np.random.default_rng(0)
    n_times = count_split_timesteps(cfg, split_name, dry_run)

    logging.info(
        "Writing split=%-16s  region=%s  sampler=%s  n_times=%d",
        split_name, region, sampler, n_times,
    )

    # One writer per variable
    writers = {
        var: open_zarr_writer(
            output_dir / split_name / f"{var}.zarr", chunk, overwrite
        )
        for var in cfg["variables"]
    }
    buffers: dict[str, list[np.ndarray]] = {var: [] for var in cfg["variables"]}

    def _flush(force: bool = False) -> None:
        for var, buf in buffers.items():
            if not buf:
                continue
            z = writers[var]
            if z is None:
                buf.clear()
                continue
            if force or len(buf) >= chunk:
                z.append(np.stack(buf, axis=0))
                buf.clear()

    var_iters = {
        var: iter_frames(cfg, var, t_start, t_end, dry_run)
        for var in cfg["variables"]
    }

    log_every = max(1, n_times // 20)
    for ti in tqdm(range(n_times), desc=f"Writing {split_name}", unit="ts"):
        for var in cfg["variables"]:
            frame = fill_nans(next(var_iters[var]), var)

            patches = (
                [frame[r : r + ps, c : c + ps]
                 for r, c in sample_train_patches(frame, cfg, rng)]
                if sampler else
                [get_fixed_patch(frame, region, ps)]
            )
            for patch in patches:
                buffers[var].append(normalize_patch(patch, var, stats))

        _flush(force=False)
        if (ti + 1) % log_every == 0:
            logging.info("  %s progress: %d / %d (%.0f%%)",
                         split_name, ti + 1, n_times, 100 * (ti + 1) / n_times)

    _flush(force=True)
    logging.info("Done writing split=%s", split_name)


# ─────────────────────────────────────────────────────────────────────────────
# VERIFICATION
# ─────────────────────────────────────────────────────────────────────────────
def verify_outputs(output_dir: Path, stats: dict, cfg: dict) -> None:
    """Check shapes, dtypes, normalisation, NaNs, and print disk usage."""
    ps = cfg["patch_size"]
    print()
    print("=" * 90)
    print(f"{'SPLIT':<16} {'VAR':<12} {'SHAPE':<26} {'MEAN':>8} {'STD':>7} "
          f"{'MIN':>8} {'MAX':>8}  {'NaNs':>6}  {'OK?'}")
    print("=" * 90)

    total_bytes = 0
    issues: list[str] = []

    for split_name in ["train", "val", "test_temporal", "test_spatial", "test_ood"]:
        for var in cfg["variables"]:
            p = output_dir / split_name / f"{var}.zarr"
            if not _zarr_exists(p):
                print(f"  MISSING  {split_name}/{var}.zarr")
                continue
            z   = zarr.open_array(str(p), mode="r")
            arr = z[:]
            total_bytes += arr.nbytes

            n_nan = int(np.sum(np.isnan(arr)))
            mu    = float(arr.mean())
            sd    = float(arr.std())
            mn    = float(arr.min())
            mx    = float(arr.max())

            shape_ok = arr.ndim == 3 and arr.shape[1] == ps and arr.shape[2] == ps
            # Normalization check only applies to train (stats computed from train)
            norm_ok  = (abs(mu) < 0.1 and abs(sd - 1.0) < 0.1) if split_name == "train" else True
            nan_ok   = n_nan == 0
            dtype_ok = arr.dtype == np.float32
            ok = "✓" if (shape_ok and norm_ok and nan_ok and dtype_ok) else "✗"

            print(
                f"{split_name:<16} {var:<12} {str(arr.shape):<26} "
                f"{mu:>8.4f} {sd:>7.4f} {mn:>8.3f} {mx:>8.3f}  "
                f"{n_nan:>6}  {ok}"
            )

            if not shape_ok:
                issues.append(f"BAD SHAPE  {split_name}/{var}: {arr.shape}")
            if split_name == "train" and not norm_ok:
                issues.append(f"NORM WARN  train/{var}: mean={mu:.4f} std={sd:.4f}")
            if not nan_ok:
                issues.append(f"NaNs       {split_name}/{var}: {n_nan} NaN values")
            if not dtype_ok:
                issues.append(f"DTYPE      {split_name}/{var}: expected float32, got {arr.dtype}")

    print("=" * 90)
    gb = total_bytes / 1e9
    print(f"\nDisk usage (loaded arrays): {gb:.2f} GB")
    print(f"Stats on disk:\n  {json.dumps(stats, indent=4)}")

    if issues:
        print(f"\n{len(issues)} issue(s):")
        for iss in issues:
            print("  ✗", iss)
    else:
        print("\nAll checks passed.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    cfg  = dict(CONFIG)

    if args.data_root:
        cfg["data_root"] = args.data_root
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    elif args.dry_run:
        cfg["output_dir"] = str(_REPO_ROOT / "processed_dryrun")

    output_dir = Path(cfg["output_dir"])
    setup_logging(output_dir)

    if args.dry_run:
        logging.info("*** DRY RUN — processing first 5 timesteps per split ***")

    # ── verify-only short-circuit ─────────────────────────────────────────
    if args.verify_only:
        stats_path = output_dir / "stats.json"
        if not stats_path.exists():
            logging.error("stats.json not found at %s", stats_path)
            sys.exit(1)
        with open(stats_path) as f:
            stats = json.load(f)
        verify_outputs(output_dir, stats, cfg)
        return

    # ── stats pass ────────────────────────────────────────────────────────
    stats_path = output_dir / "stats.json"
    if stats_path.exists() and not args.overwrite:
        logging.info("Loading existing stats from %s", stats_path)
        with open(stats_path) as f:
            stats = json.load(f)
    else:
        logging.info("Computing normalisation statistics from training data …")
        stats = compute_train_stats(cfg, args.dry_run)
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        logging.info("Stats saved → %s", stats_path)

    # ── write splits ──────────────────────────────────────────────────────
    for split_name in ["train", "val", "test_temporal", "test_spatial", "test_ood"]:
        write_split(split_name, cfg, stats, output_dir, args.overwrite, args.dry_run)

    # ── verify ────────────────────────────────────────────────────────────
    verify_outputs(output_dir, stats, cfg)
    logging.info("Pipeline complete.  Outputs in %s", output_dir)


if __name__ == "__main__":
    main()
