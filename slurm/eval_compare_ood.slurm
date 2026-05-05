#!/bin/bash
#SBATCH --job-name=eval_compare_ood
#SBATCH --output=logs/eval_compare_ood_%j.out
#SBATCH --error=logs/eval_compare_ood_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

PROJECT_DIR="$WORK/aorc_downscaling"
CONDA_ENV="downscaling_kernel"
SPLIT="test_ood"
N_SAMPLES=100
DEVICE="cuda"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs eval_results/figures

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

echo "=== Job $SLURM_JOB_ID started: $(date) ==="
echo "=== Node: $(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo ""

run_compare() {
    local VAR=$1
    echo "--- Evaluating variable: $VAR ---"
    python scripts/evaluate.py \
        --compare-variable "$VAR" \
        --compare-split "$SPLIT" \
        --n-samples "$N_SAMPLES" \
        --device "$DEVICE" \
        --compare-prefix "compare_${VAR}_ood" \
        --compare-diffusion-samples 3 \
        --compare-model-checkpoints \
"u-net:2=checkpoints/unet_${VAR}_2x_full/best.pt,\
4=checkpoints/unet_${VAR}_4x_full/best.pt,\
8=checkpoints/unet_${VAR}_8x_full/best.pt,\
16=checkpoints/unet_${VAR}_16x_full/best.pt,\
32=checkpoints/unet_${VAR}_32x_full/best.pt;\
cgan:2=checkpoints/cgan_${VAR}_2x_tacc/best.pt,\
4=checkpoints/cgan_${VAR}_4x_tacc/best.pt,\
8=checkpoints/cgan_${VAR}_8x_tacc/best.pt,\
16=checkpoints/cgan_${VAR}_16x_tacc/best.pt,\
32=checkpoints/cgan_${VAR}_32x_tacc/best.pt;\
diffusion:2=checkpoints/diffusion_${VAR}_2x_tacc/best.pt,\
4=checkpoints/diffusion_${VAR}_4x_tacc/best.pt,\
8=checkpoints/diffusion_${VAR}_8x_tacc/best.pt,\
16=checkpoints/diffusion_${VAR}_16x_tacc/best.pt,\
32=checkpoints/diffusion_${VAR}_32x_tacc/best.pt"
    echo "--- Done $VAR: $(date) ---"
}

run_compare temp
run_compare precip
run_compare humidity

echo ""
echo "=== All evaluations complete: $(date) ==="
echo "PDFs in: $PROJECT_DIR/eval_results/figures/"
