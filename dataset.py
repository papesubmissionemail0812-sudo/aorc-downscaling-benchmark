"""
dataset.py – PyTorch Dataset and DataLoader for AORC downscaling.

All scale-specific processing (anti-aliasing, downsampling, bicubic
upsample, residual) is computed on-the-fly here, so that preprocess.py
only stores the normalised HR ground-truth patches.

Install dependencies (if not already present):
    conda install -n downscaling_kernel pytorch torchvision -c pytorch -c conda-forge

Usage
-----
    python scripts/dataset.py       # runs the built-in smoke test
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import zarr
from scipy.ndimage import gaussian_filter, zoom

# ── PyTorch is an optional import so the rest of the module still loads
# ── when running preprocess.py or in notebooks without torch installed.
try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    # Minimal stub so type annotations don't explode
    class Dataset:  # type: ignore[no-redef]
        pass


def degrade_field_bicubic(y: np.ndarray, scale: int, var: str | None = None) -> np.ndarray:
    """Apply the project forward operator: Gaussian blur -> downsample -> bicubic upsample.

    Parameters
    ----------
    y : np.ndarray
        High-resolution field with shape (H, W), typically 512x512.
    scale : int
        Integer downscaling factor >= 1.
    var : str | None
        Optional variable name. If ``var == "precip"``, negative bicubic values
        are clipped to zero to match dataset preprocessing behavior.
    """
    if y.ndim != 2:
        raise ValueError(f"Expected 2D field, got shape {y.shape}")
    if scale < 1:
        raise ValueError(f"scale must be >= 1; got {scale}")
    if scale == 1:
        return y.astype(np.float32, copy=True)

    ps = y.shape[0]
    sigma = 0.5 * scale
    y_blur = gaussian_filter(y, sigma=sigma)
    x_coarse = y_blur[::scale, ::scale]
    y_hat = zoom(x_coarse, scale, order=3)[:ps, :ps]
    if var == "precip":
        y_hat = np.clip(y_hat, 0.0, None)
    return y_hat.astype(np.float32)


class AORCDataset(Dataset):
    """
    Loads normalised HR patches from disk and computes all scale-specific
    quantities on-the-fly.

    Parameters
    ----------
    processed_dir : str | Path
        Root of the processed/ directory written by preprocess.py.
    split : str
        One of "train", "val", "test_temporal", "test_spatial", "test_ood".
    variables : list[str]
        Subset of ["precip", "humidity", "temp"].
    scale : int
        Downscaling factor, one of [2, 4, 8, 16, 32].
    mode : str
        What __getitem__ puts in result[var]["target"]:
          "residual" → normalised (y - y_hat)     shape (1, 512, 512)
          "full"     → normalised y               shape (1, 512, 512)
          "both"     → stack [y_norm, res_norm]   shape (2, 512, 512)
    augment : bool
        Random 90° rotations + left-right flips applied to y before
        computing x / y_hat / residual. Use only for train split.
    """

    def __init__(
        self,
        processed_dir: str | Path,
        split: str,
        variables: list[str],
        scale: int,
        mode: str = "residual",
        augment: bool = False,
        max_samples: int | None = None,
        target_scale: int | None = None,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is required to use AORCDataset.  "
                "Install with: conda install pytorch -c pytorch -c conda-forge"
            )
        assert mode in ("residual", "full", "both"), \
            f"mode must be 'residual', 'full', or 'both'; got {mode!r}"
        assert scale in (2, 4, 8, 16, 32), \
            f"scale must be one of [2, 4, 8, 16, 32]; got {scale}"

        self.scale        = scale
        self.target_scale = target_scale
        self.mode         = mode
        self.augment      = augment
        self.variables    = variables
        processed_dir  = Path(processed_dir)

        with open(processed_dir / "stats.json") as f:
            self.stats: dict = json.load(f)

        # Memory-mapped zarr arrays (no data loaded yet)
        split_dir  = processed_dir / split
        self.data  = {
            var: zarr.open(str(split_dir / f"{var}.zarr"), mode="r")
            for var in variables
        }
        self.n_samples = len(next(iter(self.data.values())))

        if max_samples is not None and max_samples < self.n_samples:
            rng = np.random.default_rng(seed=42)
            self._subset_idx = np.sort(
                rng.choice(self.n_samples, size=max_samples, replace=False))
            self.n_samples = max_samples
        else:
            self._subset_idx = None

    # ── dataset protocol ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict:
        actual = int(self._subset_idx[idx]) if self._subset_idx is not None else idx
        result = {}
        for var in self.variables:
            result[var] = self._process_one(actual, var)
        return result

    # ── per-variable processing ───────────────────────────────────────────

    def _process_one(self, idx: int, var: str) -> dict:
        # 1. Load normalised y from disk
        y_norm = np.array(self.data[var][idx], dtype=np.float32)   # (512, 512)

        # 2. Denorm → physical units
        y = self._denorm(y_norm, var)                               # (512, 512)

        # 3. Optional spatial augmentation applied to y in physical space
        #    (keeps x / y_hat / residual geometrically consistent with y)
        if self.augment:
            k = int(np.random.randint(0, 4))
            if k:
                y = np.rot90(y, k).copy()
            if np.random.rand() > 0.5:
                y = np.fliplr(y).copy()

        # 4. Anti-alias + downsample + bicubic upsample
        ps       = y.shape[0]                                       # 512
        sigma    = 0.5 * self.scale
        y_blur   = gaussian_filter(y, sigma=sigma)
        x_coarse = y_blur[:: self.scale, :: self.scale]             # (ps/s, ps/s)
        y_hat    = zoom(x_coarse, self.scale, order=3)[:ps, :ps]    # (512, 512)

        # 5. Clip negatives for precip
        if var == "precip":
            y_hat = np.clip(y_hat, 0.0, None)

        # 6. Normalise everything, then compute residual in normalised space
        #    so that res_n == y_n − yh_n exactly (critical for precip where
        #    the log1p nonlinearity breaks the physical-space identity).
        y_n   = self._norm(y,        var)
        x_n   = self._norm(x_coarse, var)
        yh_n  = self._norm(y_hat,    var)
        res_n = y_n - yh_n

        # 7. Upsample x to 512×512 for stacking (bicubic, same order as y_hat)
        x_up = zoom(x_n, self.scale, order=3)[:ps, :ps]            # (512, 512)

        # 8. Build model input: [y_hat_norm, x_upsampled_norm]  (2, 512, 512)
        model_input = np.stack([yh_n, x_up], axis=0)               # (2, 512, 512)

        # 9. Build target
        if self.target_scale is not None:
            # Cascade mode: target is the intermediate at target_scale, not full HR.
            # E.g. scale=32, target_scale=4 → learn to go from 32x LR to 4x LR.
            sigma_t    = 0.5 * self.target_scale
            y_blur_t   = gaussian_filter(y, sigma=sigma_t)
            x_coarse_t = y_blur_t[::self.target_scale, ::self.target_scale]
            y_hat_t    = zoom(x_coarse_t, self.target_scale, order=3)[:ps, :ps]
            if var == "precip":
                y_hat_t = np.clip(y_hat_t, 0.0, None)
            y_hat_t_n  = self._norm(y_hat_t, var)
            if self.mode == "residual":
                target = (y_hat_t_n - yh_n)[None]
            elif self.mode == "full":
                target = y_hat_t_n[None]
            else:
                target = np.stack([y_hat_t_n, y_hat_t_n - yh_n], axis=0)
        elif self.mode == "residual":
            target = res_n[None]                                    # (1, 512, 512)
        elif self.mode == "full":
            target = y_n[None]                                      # (1, 512, 512)
        else:  # "both"
            target = np.stack([y_n, res_n], axis=0)                 # (2, 512, 512)

        return {
            "input":    torch.from_numpy(model_input),              # (2,  512, 512)
            "target":   torch.from_numpy(target),                   # (1+, 512, 512)
            "y":        torch.from_numpy(y_n[None]),                # (1,  512, 512)
            "y_hat":    torch.from_numpy(yh_n[None]),               # (1,  512, 512)
            "residual": torch.from_numpy(res_n[None]),              # (1,  512, 512)
            "x":        torch.from_numpy(x_n[None]),                # (1,  ps/s, ps/s)
        }

    # ── normalisation helpers ─────────────────────────────────────────────

    def _denorm(self, x_norm: np.ndarray, var: str) -> np.ndarray:
        """Disk-stored normalised value → physical units."""
        s = self.stats[var]
        x = x_norm * s["std"] + s["mean"]
        if var == "precip":
            x = np.expm1(x)     # reverse log1p
        return x.astype(np.float32)

    def _norm(self, x: np.ndarray, var: str) -> np.ndarray:
        """Physical units → normalised (log1p first for precip)."""
        s = self.stats[var]
        if var == "precip":
            x = np.log1p(np.clip(x, 0.0, None))
        std = s["std"] if s["std"] > 1e-10 else 1.0
        return ((x - s["mean"]) / std).astype(np.float32)

    # _norm_residual removed: residual is now computed as y_norm − y_hat_norm
    # in normalised space, which guarantees pred + y_hat == y at inference
    # even for precip (where log1p breaks the physical-space identity).


# ─────────────────────────────────────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────────────────────────────────────
def make_dataloaders(
    processed_dir: str | Path,
    variables: list[str],
    scale: int,
    mode: str = "residual",
    batch_size: int = 8,
    num_workers: int = 4,
) -> dict[str, "DataLoader"]:
    """
    Build DataLoaders for all five splits.

    Returns a dict with keys:
        "train", "val", "test_temporal", "test_spatial", "test_ood"
    """
    loaders = {}
    for split in ("train", "val", "test_temporal", "test_spatial", "test_ood"):
        is_train = split == "train"
        ds = AORCDataset(
            processed_dir=processed_dir,
            split=split,
            variables=variables,
            scale=scale,
            mode=mode,
            augment=is_train,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
        )
        print(f"  {split:<16}  {len(ds):>7} patches")
    return loaders


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    processed_dir = Path(__file__).resolve().parents[1] / "processed_dryrun"
    if not (processed_dir / "stats.json").exists():
        print(f"Run  python scripts/preprocess.py --dry-run  first.")
        sys.exit(1)

    print(f"Loading from: {processed_dir}\n")
    print("DataLoader sizes:")
    loaders = make_dataloaders(
        processed_dir=processed_dir,
        variables=["precip", "humidity", "temp"],
        scale=4,
        mode="residual",
        batch_size=2,
        num_workers=0,
    )

    print("\nSingle batch shapes (scale=4):")
    batch = next(iter(loaders["train"]))
    for var in ["precip", "humidity", "temp"]:
        inp = batch[var]["input"]
        tgt = batch[var]["target"]
        x   = batch[var]["x"]
        print(
            f"  {var:<10}  input {tuple(inp.shape)}  "
            f"target {tuple(tgt.shape)}  x {tuple(x.shape)}"
        )
        assert inp.shape  == (2, 2, 512, 512), f"Unexpected input shape: {inp.shape}"
        assert tgt.shape  == (2, 1, 512, 512), f"Unexpected target shape: {tgt.shape}"
        assert x.shape    == (2, 1, 128, 128), f"Unexpected x shape: {x.shape}"

    print("\nSmoke test passed.")
