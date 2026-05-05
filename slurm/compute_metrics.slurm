#!/bin/bash
#SBATCH --job-name=metrics_rep
#SBATCH --output=logs/metrics_representative_%j.out
#SBATCH --error=logs/metrics_representative_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --dependency=afterok:3136374
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

PROJECT_DIR="$WORK/aorc_downscaling"
CONDA_ENV="downscaling_kernel"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs eval_results/metrics

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export WANDB_MODE=offline
# MS-SSIM runs on GPU if available; all other ops are CPU-only.
export CUDA_VISIBLE_DEVICES=0

echo "=== Job $SLURM_JOB_ID started: $(date) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python scripts/compute_metrics.py \
    > logs/metrics_representative_${SLURM_JOB_ID}.log 2>&1

echo "=== Finished: $(date) ==="
