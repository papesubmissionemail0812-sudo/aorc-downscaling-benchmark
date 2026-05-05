#!/bin/bash
#SBATCH --job-name=unet_precip_rerun
#SBATCH --output=logs/unet_precip_rerun_%j.out
#SBATCH --error=logs/unet_precip_rerun_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=36:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

PROJECT_DIR="$WORK/aorc_downscaling"
CONDA_ENV="downscaling_kernel"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export WANDB_MODE=offline

echo "=== Job $SLURM_JOB_ID started: $(date) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Run all three scale factors in parallel, one per GPU
CUDA_VISIBLE_DEVICES=0 python scripts/train.py \
    --config scripts/configs/unet_precip_8x_v2.yaml \
    > logs/unet_precip_8x_v2_${SLURM_JOB_ID}.log 2>&1 &
PID_8X=$!

CUDA_VISIBLE_DEVICES=1 python scripts/train.py \
    --config scripts/configs/unet_precip_16x_v2.yaml \
    > logs/unet_precip_16x_v2_${SLURM_JOB_ID}.log 2>&1 &
PID_16X=$!

CUDA_VISIBLE_DEVICES=2 python scripts/train.py \
    --config scripts/configs/unet_precip_32x_v2.yaml \
    > logs/unet_precip_32x_v2_${SLURM_JOB_ID}.log 2>&1 &
PID_32X=$!

echo "PIDs: 8x=$PID_8X  16x=$PID_16X  32x=$PID_32X"

wait $PID_8X;  echo "8x  exited: $(date) rc=$?"
wait $PID_16X; echo "16x exited: $(date) rc=$?"
wait $PID_32X; echo "32x exited: $(date) rc=$?"

echo "=== All done: $(date) ==="
