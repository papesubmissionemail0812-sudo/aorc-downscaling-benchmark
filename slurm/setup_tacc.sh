#!/bin/bash
# Run once on TACC LS6 to set up the environment.
# Usage: bash scripts/slurm/setup_tacc.sh
set -e

PROJECT_DIR="${AORC_BASE:-$HOME/aorc_downscaling}"
CONDA_ENV="downscaling_kernel"
CONDA_SH="${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"

echo "Setting up AORC downscaling project on TACC LS6..."
echo "Project dir: $PROJECT_DIR"

mkdir -p "$PROJECT_DIR"/{logs,checkpoints,eval_results}

# Load CUDA
module load cuda 2>/dev/null || echo "WARN: no cuda module found (ok on login node)"

# Activate conda
if [ ! -f "$CONDA_SH" ]; then
    echo "ERROR: miniconda not found at ${CONDA_PREFIX:-$HOME/miniconda3}"
    echo "Install it first:"
    echo "  cd \$WORK"
    echo "  wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
    echo "  bash Miniconda3-latest-Linux-x86_64.sh -b -p \${CONDA_PREFIX:-$HOME/miniconda3}"
    exit 1
fi
source "$CONDA_SH"
echo "conda: $(conda --version)"

# Create conda environment if it doesn't exist
if conda env list | grep -q "$CONDA_ENV"; then
    echo "Conda env '$CONDA_ENV' already exists, activating..."
else
    echo "Creating conda env '$CONDA_ENV'..."
    conda create -n "$CONDA_ENV" python=3.11 -y
fi
conda activate "$CONDA_ENV"

# Install PyTorch with CUDA support
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies
pip install "zarr>=2,<3" "numcodecs<0.13" xarray scipy numpy
pip install wandb pyyaml tqdm tabulate scikit-image
pip install basicsr

# Verify
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"

echo ""
echo "Setup complete."
echo "Next steps:"
echo "  1. Copy processed data into $PROJECT_DIR/processed/"
echo "  2. wandb login"
echo "  3. Edit SLURM scripts: sed -i 's/CHANGE_ME/YOUR_ALLOCATION/' scripts/slurm/*.slurm"
echo "  4. Submit: bash scripts/slurm/submit_all_unet.sh"
