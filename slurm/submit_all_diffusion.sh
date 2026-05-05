#!/bin/bash
# Submit all 3 diffusion training jobs to SLURM.
# All three variables run in parallel (independent data paths).
#
# Usage: bash scripts/slurm/submit_all_diffusion.sh

cd "$HOME/ls6/aorc_downscaling" || { echo "Project dir not found"; exit 1; }

if [ ! -d "processed" ]; then
    echo "ERROR: processed/ directory not found. Copy data first."
    exit 1
fi

JOB_TEMP=$(sbatch --parsable scripts/slurm/train_diffusion_temp.slurm)
echo "Submitted temp:     job $JOB_TEMP"

JOB_PREC=$(sbatch --parsable scripts/slurm/train_diffusion_precip.slurm)
echo "Submitted precip:   job $JOB_PREC"

JOB_HUM=$(sbatch --parsable scripts/slurm/train_diffusion_humidity.slurm)
echo "Submitted humidity: job $JOB_HUM"

echo ""
echo "Monitor with:  squeue -u $USER"
echo "Check logs:    tail -f logs/diff_temp_${JOB_TEMP}.out"
echo "Sync wandb:    wandb sync logs/wandb/  (after jobs complete)"
echo ""
echo "Timing check: after Batch 1 of any job finishes, run:"
echo "  grep 'Epoch' logs/diff_temp_<2x_log> | tail -5"
echo "to confirm per-epoch time before relying on the 18 h wall-clock limit."
