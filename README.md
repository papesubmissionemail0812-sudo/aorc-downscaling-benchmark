# AORC Texas Climate Downscaling Benchmark

This repository provides the code for a climate downscaling (super-resolution) benchmark built on the NOAA Analysis of Record for Calibration (AORC) 1 km reanalysis over Texas. The benchmark evaluates statistical downscaling models — U-Net, cGAN, and diffusion — at scaling factors of 2×, 4×, 8×, 16×, and 32× across three meteorological variables (2 m temperature, specific humidity, precipitation), using five train/test splits designed to probe temporal, spatial, and out-of-distribution generalization. Performance is assessed via four complementary recoverability axes: variance, distributional fidelity (Jensen–Shannon), spatial structure (variogram), and tail extremes.

## Dataset

The dataset is available on Hugging Face: [DATASET_URL]

Download and set the `AORC_BASE` environment variable to the dataset root:

```bash
export AORC_BASE=/path/to/aorc_downscaling
```

## Installation

Requires Python 3.11+ and CUDA 12.4 (for GPU training).

```bash
pip install -r requirements.txt
```

## Preprocessing

If starting from raw AORC data, run preprocessing to generate the normalized zarr splits:

```bash
python preprocess.py --data-dir $AORC_BASE/data --output-dir $AORC_BASE/processed
```

The preprocessed zarr arrays are also available directly from the Hugging Face dataset.

## Training

Each model is trained per variable and per scale using a YAML config file.

**U-Net:**
```bash
python train.py --config configs/unet_temp_8x.yaml --no-wandb
```

**cGAN:**
```bash
python train.py --config configs/cgan_precip_8x.yaml --no-wandb
```

**Diffusion (EDM):**
```bash
python train.py --config configs/diffusion_humidity_8x.yaml --no-wandb
```

To enable Weights & Biases logging, set `wandb: true` and `entity: your_entity` in the config and omit `--no-wandb`.

SLURM job scripts for all model/variable/scale combinations are provided in `slurm/`. Edit `YOUR_ALLOCATION` and `your@email.com` before submitting.

## Evaluation

### Full evaluation pipeline

```bash
python eval/evaluate_all_metrics.py \
    --checkpoint-dir $AORC_BASE/checkpoints \
    --processed-dir $AORC_BASE/processed \
    --output-dir $AORC_BASE/eval_results
```

This runs in sequence:
1. Representative sample generation (`evaluate_representative.py`)
2. Standard metrics: RMSE, PSNR, SSIM, CRPS (`compute_metrics.py`)
3. Recoverability metrics: variance, distribution, structure, extreme (`recoverability_metrics.py`)

### Individual steps

```bash
# Generate representative evaluation predictions
python evaluate_representative.py \
    --processed-dir $AORC_BASE/processed \
    --checkpoint-dir $AORC_BASE/checkpoints \
    --output-dir $AORC_BASE/eval_results/representative_eval

# Compute standard metrics from predictions
python compute_metrics.py \
    --eval-dir $AORC_BASE/eval_results/representative_eval

# Compute recoverability curves (bicubic baseline)
python recoverability_metrics.py \
    --processed-split test_ood \
    --n-samples 128 \
    --output-dir $AORC_BASE/eval_results/recoverability_test_ood
```

## Repository Structure

```
├── train.py                     # Unified training script (U-Net / cGAN / Diffusion)
├── dataset.py                   # AORCDataset PyTorch Dataset with on-the-fly degradation
├── evaluate.py                  # Full evaluation pipeline
├── evaluate_representative.py   # Representative subset evaluation
├── preprocess.py                # Raw AORC → normalized zarr conversion
├── recoverability_metrics.py    # Four-axis recoverability scoring
├── compute_metrics.py           # RMSE / PSNR / SSIM / CRPS computation
├── models/
│   ├── unet.py                  # U-Net encoder-decoder
│   ├── cgan.py                  # cGAN with RRDB generator + PatchGAN discriminator
│   ├── diffusion.py             # EDM diffusion model (Karras et al. 2022)
│   └── corrdiff.py              # Correlation-aware diffusion variant
├── losses/
│   └── losses.py                # MSE, perceptual, adversarial, frequency, precip losses
├── configs/                     # YAML training configs (model × variable × scale)
├── slurm/                       # SLURM job scripts for HPC clusters
└── eval/
    └── evaluate_all_metrics.py  # Top-level evaluation entry point
```

## Degradation Operator

Low-resolution inputs are generated on-the-fly during training and evaluation:

```python
from scipy.ndimage import gaussian_filter, zoom

def degrade(y_hr, scale):
    sigma  = 0.5 * scale
    y_blur = gaussian_filter(y_hr, sigma=sigma)
    x_lr   = y_blur[::scale, ::scale]
    return zoom(x_lr, scale, order=3)[:512, :512]
```

## License

MIT License. See `LICENSE` for details.
