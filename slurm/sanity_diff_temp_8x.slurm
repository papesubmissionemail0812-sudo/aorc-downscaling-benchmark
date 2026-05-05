#!/bin/bash
#SBATCH --job-name=sanity_diff_t8x
#SBATCH --output=${AORC_BASE:-.}/logs/sanity_diff_temp_8x_%j.out
#SBATCH --error=${AORC_BASE:-.}/logs/sanity_diff_temp_8x_%j.err
#SBATCH --partition=gpu-a100-dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_ALLOCATION

PROJECT_DIR="${AORC_BASE:-$HOME/aorc_downscaling}"
CONDA_ENV="downscaling_kernel"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Sanity check started: $(date) ==="
echo "=== Node: $(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader
echo ""

START=$(date +%s)

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
    --config scripts/configs/diffusion_temp_8x_tacc.yaml \
    --epochs 2 \
    --no-wandb \
    2>&1

EXIT_CODE=$?
END=$(date +%s)
ELAPSED=$(( END - START ))
MINUTES=$(( ELAPSED / 60 ))
SECS=$(( ELAPSED % 60 ))

echo ""
echo "=== Sanity check finished: $(date) ==="
echo "=== Exit code: $EXIT_CODE ==="
echo "=== Wall time for 2 epochs: ${MINUTES}m ${SECS}s ==="

if [ $EXIT_CODE -eq 0 ]; then
    PROJ_PER_SCALE=$(( MINUTES * 4 ))
    PROJ_H=$(( PROJ_PER_SCALE / 60 ))
    PROJ_M=$(( PROJ_PER_SCALE % 60 ))
    echo ""
    echo "SUCCESS"
    echo "  Projected 8-epoch time per scale : ${PROJ_PER_SCALE}m (${PROJ_H}h ${PROJ_M}m)"
    echo "  Batch-1 wall time (3 scales/GPU) : ~${PROJ_H}h ${PROJ_M}m"
    echo "  Batch-2 wall time (2 scales/GPU) : ~${PROJ_H}h ${PROJ_M}m"
    echo "  Per-variable job total           : ~$(( PROJ_H * 2 ))h"
    echo "  All 3 vars in parallel           : ~$(( PROJ_H * 2 ))h  <-- this is your compute budget"
else
    echo "FAILED — check error output above"
fi
