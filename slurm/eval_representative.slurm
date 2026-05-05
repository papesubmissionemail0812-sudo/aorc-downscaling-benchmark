#!/bin/bash
#SBATCH --job-name=eval_rep
#SBATCH --output=logs/eval_representative_%j.out
#SBATCH --error=logs/eval_representative_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=36:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --dependency=afterok:3135450
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

PROJECT_DIR="$WORK/aorc_downscaling"
CONDA_ENV="downscaling_kernel"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs eval_results/representative_eval

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"
export WANDB_MODE=offline

echo "=== Job $SLURM_JOB_ID started: $(date) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# One process per variable, each pinned to its own GPU.
# All three run simultaneously; eval script has per-file resume logic
# so a restart after timeout picks up where it left off.

CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_representative.py \
    --variable precip \
    > logs/eval_precip_${SLURM_JOB_ID}.log 2>&1 &
PID_PRECIP=$!

CUDA_VISIBLE_DEVICES=1 python scripts/evaluate_representative.py \
    --variable humidity \
    > logs/eval_humidity_${SLURM_JOB_ID}.log 2>&1 &
PID_HUMIDITY=$!

CUDA_VISIBLE_DEVICES=2 python scripts/evaluate_representative.py \
    --variable temp \
    > logs/eval_temp_${SLURM_JOB_ID}.log 2>&1 &
PID_TEMP=$!

echo "PIDs: precip=$PID_PRECIP  humidity=$PID_HUMIDITY  temp=$PID_TEMP"

wait $PID_PRECIP;   echo "precip   exited: $(date) rc=$?"
wait $PID_HUMIDITY; echo "humidity exited: $(date) rc=$?"
wait $PID_TEMP;     echo "temp     exited: $(date) rc=$?"

echo "=== All done: $(date) ==="
