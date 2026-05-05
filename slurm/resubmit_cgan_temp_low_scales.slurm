#!/bin/bash
#SBATCH --job-name=cgan_temp_low
#SBATCH --output=logs/cgan_temp_low_%j.out
#SBATCH --error=logs/cgan_temp_low_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=48:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

# Resubmit for cgan_temp 2x, 4x, 8x which failed due to disk quota exceeded
# when downloading VGG16 weights. Weights are now cached; 16x and 32x already
# completed successfully and are NOT rerun here.

PROJECT_DIR="${AORC_BASE:-$HOME/aorc_downscaling}"
CONDA_ENV="downscaling_kernel"
VAR="temp"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export WANDB_MODE=online

echo "=== Job $SLURM_JOB_ID started: $(date) ==="
echo "=== Node: $(hostname) ==="
echo "=== GPUs: ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

if [ ! -d "$PROJECT_DIR/processed" ]; then
    echo "ERROR: processed/ directory not found at $PROJECT_DIR"
    exit 1
fi

echo "=== Launching scales 2x, 4x, 8x ==="

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
    --config scripts/configs/cgan_${VAR}_2x_tacc.yaml \
    > logs/cgan_${VAR}_2x_${SLURM_JOB_ID}.log 2>&1 &
PID_2X=$!

CUDA_VISIBLE_DEVICES=1 python scripts/train.py \
    --config scripts/configs/cgan_${VAR}_4x_tacc.yaml \
    > logs/cgan_${VAR}_4x_${SLURM_JOB_ID}.log 2>&1 &
PID_4X=$!

CUDA_VISIBLE_DEVICES=2 python scripts/train.py \
    --config scripts/configs/cgan_${VAR}_8x_tacc.yaml \
    > logs/cgan_${VAR}_8x_${SLURM_JOB_ID}.log 2>&1 &
PID_8X=$!

wait $PID_2X; EC_2X=$?
wait $PID_4X; EC_4X=$?
wait $PID_8X; EC_8X=$?

echo ""
echo "=== Training complete: $(date) ==="
echo "Exit codes: 2x=$EC_2X  4x=$EC_4X  8x=$EC_8X"

FAILED=0
for EC in $EC_2X $EC_4X $EC_8X; do
    if [ "$EC" -ne 0 ]; then FAILED=$((FAILED + 1)); fi
done

if [ $FAILED -gt 0 ]; then
    echo "WARNING: $FAILED scale(s) failed. Check logs."
    exit 1
else
    echo "All 3 scales completed successfully."
fi
