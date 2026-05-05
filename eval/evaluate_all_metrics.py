#!/usr/bin/env python3
"""
Top-level evaluation entry point for the AORC downscaling benchmark.

Runs the full evaluation pipeline in sequence:
  1. Generate representative predictions for all models / scales / splits
  2. Compute standard metrics (RMSE, PSNR, SSIM, CRPS)
  3. Compute recoverability metrics (variance, distribution, structure, extreme)

Usage:
    python eval/evaluate_all_metrics.py \\
        --checkpoint-dir /path/to/checkpoints \\
        --processed-dir  /path/to/processed \\
        --output-dir     /path/to/eval_results

Set AORC_BASE to the dataset root as an alternative to --processed-dir:
    export AORC_BASE=/path/to/aorc_downscaling
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Add the repo root (parent of this file's directory) to sys.path so that
# the sibling scripts (evaluate_representative, compute_metrics, etc.) are importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def run(cmd: list[str], desc: str) -> None:
    print(f"\n{'='*60}")
    print(f"STEP: {desc}")
    print(f"CMD : {' '.join(cmd)}")
    print("=" * 60, flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f"WARNING: '{desc}' exited with code {result.returncode}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full AORC benchmark evaluation pipeline.")
    p.add_argument(
        "--checkpoint-dir",
        default=os.environ.get("AORC_BASE", str(REPO_ROOT.parent / "checkpoints")),
        help="Directory containing model checkpoint subdirectories.",
    )
    p.add_argument(
        "--processed-dir",
        default=os.path.join(os.environ.get("AORC_BASE", str(REPO_ROOT.parent)), "processed"),
        help="Directory containing preprocessed zarr splits.",
    )
    p.add_argument(
        "--output-dir",
        default=os.path.join(os.environ.get("AORC_BASE", str(REPO_ROOT.parent)), "eval_results"),
        help="Root directory for all evaluation outputs.",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=["test_ood", "test_temporal", "test_spatial"],
        help="Which test splits to evaluate.",
    )
    p.add_argument(
        "--n-samples",
        type=int,
        default=128,
        help="Number of samples for recoverability metrics.",
    )
    p.add_argument(
        "--skip-representative",
        action="store_true",
        help="Skip step 1 (prediction generation) if already done.",
    )
    p.add_argument(
        "--skip-metrics",
        action="store_true",
        help="Skip step 2 (standard metric computation).",
    )
    p.add_argument(
        "--skip-recoverability",
        action="store_true",
        help="Skip step 3 (recoverability metric computation).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    processed_dir  = Path(args.processed_dir)
    output_dir     = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable

    # ── Step 1: Representative predictions ───────────────────────────────
    if not args.skip_representative:
        run(
            [
                python, str(REPO_ROOT / "evaluate_representative.py"),
                "--processed-dir", str(processed_dir),
                "--checkpoint-dir", str(checkpoint_dir),
                "--output-dir",     str(output_dir / "representative_eval"),
            ],
            "Generate representative evaluation predictions",
        )
    else:
        print("Skipping step 1 (--skip-representative).")

    # ── Step 2: Standard metrics ──────────────────────────────────────────
    if not args.skip_metrics:
        run(
            [
                python, str(REPO_ROOT / "compute_metrics.py"),
                "--eval-dir", str(output_dir / "representative_eval"),
                "--output-dir", str(output_dir / "metrics"),
            ],
            "Compute RMSE / PSNR / SSIM / CRPS",
        )
    else:
        print("Skipping step 2 (--skip-metrics).")

    # ── Step 3: Recoverability metrics (per split) ────────────────────────
    if not args.skip_recoverability:
        for split in args.splits:
            run(
                [
                    python, str(REPO_ROOT / "recoverability_metrics.py"),
                    "--processed-split", split,
                    "--n-samples",       str(args.n_samples),
                    "--output-dir",      str(output_dir / f"recoverability_{split}"),
                ],
                f"Recoverability metrics — {split}",
            )
    else:
        print("Skipping step 3 (--skip-recoverability).")

    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"Results written to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
