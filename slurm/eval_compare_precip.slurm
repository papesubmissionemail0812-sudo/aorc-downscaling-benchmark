#!/bin/bash
#SBATCH --job-name=eval_precip
#SBATCH --output=logs/eval_precip_%j.out
#SBATCH --error=logs/eval_precip_%j.err
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=your@email.com

PROJECT_DIR="$WORK/aorc_downscaling"
CONDA_ENV="downscaling_kernel"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
mkdir -p logs eval_results/figures

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

echo "=== Job $SLURM_JOB_ID started: $(date) ==="
echo "=== Node: $(hostname) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python scripts/evaluate.py \
    --compare-variable precip \
    --compare-split test_ood \
    --n-samples 100 \
    --device cuda \
    --compare-prefix compare_precip_ood \
    --compare-diffusion-samples 3 \
    --compare-model-checkpoints \
"u-net:2=checkpoints/unet_precip_2x_full/best.pt,\
4=checkpoints/unet_precip_4x_full/best.pt,\
8=checkpoints/unet_precip_8x_full/best.pt,\
16=checkpoints/unet_precip_16x_full/best.pt,\
32=checkpoints/unet_precip_32x_full/best.pt;\
cgan:2=checkpoints/cgan_precip_2x_tacc/best.pt,\
4=checkpoints/cgan_precip_4x_tacc/best.pt,\
8=checkpoints/cgan_precip_8x_tacc/best.pt,\
16=checkpoints/cgan_precip_16x_tacc/best.pt,\
32=checkpoints/cgan_precip_32x_tacc/best.pt;\
diffusion:2=checkpoints/diffusion_precip_2x_tacc/best.pt,\
4=checkpoints/diffusion_precip_4x_tacc/best.pt,\
8=checkpoints/diffusion_precip_8x_tacc/best.pt,\
16=checkpoints/diffusion_precip_16x_tacc/best.pt,\
32=checkpoints/diffusion_precip_32x_tacc/best.pt"

echo "=== Done: $(date) ==="
