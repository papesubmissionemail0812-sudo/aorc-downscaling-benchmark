#!/bin/bash
#SBATCH --job-name=cgan_humidity
#SBATCH --output=logs/cgan_humidity_%j.out
#SBATCH --error=logs/cgan_humidity_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=48:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

# ── Configuration (edit these) ────────────────────────────────────────────
PROJECT_DIR="${AORC_BASE:-$HOME/aorc_downscaling}"
CONDA_ENV="downscaling_kernel"
VAR="humidity"

# ── Environment ──────────────────────────────────────────────────────────
source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
# Online wandb so we can monitor progress from the dashboard in real time.
# Requires that `wandb login` has already been run once inside $CONDA_ENV
# on this filesystem (the credentials live in $HOME/.netrc).
export WANDB_MODE=online

# ── Verify setup ─────────────────────────────────────────────────────────
echo "=== Job $SLURM_JOB_ID started: $(date) ==="
echo "=== Node: $(hostname) ==="
echo "=== GPUs: ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

if [ ! -d "$PROJECT_DIR/processed" ]; then
    echo "ERROR: processed/ directory not found at $PROJECT_DIR"
    exit 1
fi

# ── Batch 1: scales 2x, 4x, 8x on GPUs 0, 1, 2 ─────────────────────────
echo "=== Batch 1: launching scales 2x, 4x, 8x ==="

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

wait $PID_2X;  EC_2X=$?
wait $PID_4X;  EC_4X=$?
wait $PID_8X;  EC_8X=$?

echo "  2x exit: $EC_2X | 4x exit: $EC_4X | 8x exit: $EC_8X"
echo "  Batch 1 done: $(date)"

# ── Batch 2: scales 16x, 32x on GPUs 0, 1 ────────────────────────────────
echo "=== Batch 2: launching scales 16x, 32x ==="

CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
    --config scripts/configs/cgan_${VAR}_16x_tacc.yaml \
    > logs/cgan_${VAR}_16x_${SLURM_JOB_ID}.log 2>&1 &
PID_16X=$!

CUDA_VISIBLE_DEVICES=1 python scripts/train.py \
    --config scripts/configs/cgan_${VAR}_32x_tacc.yaml \
    > logs/cgan_${VAR}_32x_${SLURM_JOB_ID}.log 2>&1 &
PID_32X=$!

wait $PID_16X; EC_16X=$?
wait $PID_32X; EC_32X=$?

echo "  16x exit: $EC_16X | 32x exit: $EC_32X"
echo "  Batch 2 done: $(date)"

# ── Summary ──────────────────────────────────────────────────────────────
echo ""
echo "=== All training complete: $(date) ==="
echo "Exit codes: 2x=$EC_2X  4x=$EC_4X  8x=$EC_8X  16x=$EC_16X  32x=$EC_32X"

FAILED=0
for EC in $EC_2X $EC_4X $EC_8X $EC_16X $EC_32X; do
    if [ "$EC" -ne 0 ]; then FAILED=$((FAILED + 1)); fi
done

if [ $FAILED -gt 0 ]; then
    echo "WARNING: $FAILED scale(s) failed. Check logs."
    exit 1
else
    echo "All 5 scales completed successfully."
fi
