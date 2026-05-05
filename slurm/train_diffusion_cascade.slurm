#!/bin/bash
#SBATCH --job-name=diff_cascade
#SBATCH --output=logs/diff_cascade_%j.out
#SBATCH --error=logs/diff_cascade_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=24:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

# Cascade diffusion: 32x -> 4x for all three variables in parallel.
# Trains the diffusion model to predict the 4x-bicubic-upsampled intermediate
# from the 32x coarse input. The pretrained 4x UNet then refines it to full res.

PROJECT_DIR="${AORC_BASE:-$HOME/aorc_downscaling}"
CONDA_ENV="downscaling_kernel"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs checkpoints

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== Job $SLURM_JOB_ID started: $(date) ==="
echo "=== Node: $(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

if [ ! -d "$PROJECT_DIR/processed" ]; then
    echo "ERROR: processed/ directory not found at $PROJECT_DIR"
    exit 1
fi

echo "=== Launching cascade diffusion 32x->4x: temp / precip / humidity ==="

CUDA_VISIBLE_DEVICES=0 python scripts/train.py     --config scripts/configs/diffusion_temp_cascade_32x4x_tacc.yaml     > logs/diff_cascade_temp_${SLURM_JOB_ID}.log 2>&1 &
PID_TEMP=$!

CUDA_VISIBLE_DEVICES=1 python scripts/train.py     --config scripts/configs/diffusion_precip_cascade_32x4x_tacc.yaml     > logs/diff_cascade_precip_${SLURM_JOB_ID}.log 2>&1 &
PID_PRECIP=$!

CUDA_VISIBLE_DEVICES=2 python scripts/train.py     --config scripts/configs/diffusion_humidity_cascade_32x4x_tacc.yaml     > logs/diff_cascade_humidity_${SLURM_JOB_ID}.log 2>&1 &
PID_HUMIDITY=$!

wait $PID_TEMP;     EC_TEMP=$?
wait $PID_PRECIP;   EC_PRECIP=$?
wait $PID_HUMIDITY; EC_HUMIDITY=$?

echo ""
echo "=== All cascade runs complete: $(date) ==="
echo "Exit codes: temp=$EC_TEMP  precip=$EC_PRECIP  humidity=$EC_HUMIDITY"

FAILED=0
for EC in $EC_TEMP $EC_PRECIP $EC_HUMIDITY; do
    if [ "$EC" -ne 0 ]; then FAILED=$((FAILED + 1)); fi
done

if [ $FAILED -gt 0 ]; then
    echo "WARNING: $FAILED variable(s) failed. Check per-variable logs."
    exit 1
else
    echo "All three cascade runs completed successfully."
    echo "Checkpoints saved to checkpoints/diffusion_{temp,precip,humidity}_cascade_32x4x_tacc/best.pt"
fi
