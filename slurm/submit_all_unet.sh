#!/bin/bash
# Submit all 3 U-Net training jobs to SLURM.
# Temperature and precipitation run in parallel (independent).
# Humidity runs after temperature completes (same data access pattern).
#
# Usage: bash scripts/slurm/submit_all_unet.sh

cd "$HOME/ls6/aorc_downscaling" || { echo "Project dir not found"; exit 1; }

# Verify data exists
if [ ! -d "processed" ]; then
    echo "ERROR: processed/ directory not found. Copy data first."
    exit 1
fi

# Submit temperature
JOB_TEMP=$(sbatch --parsable scripts/slurm/train_unet_temp.slurm)
echo "Submitted temperature: job $JOB_TEMP"

# Submit humidity after temperature (avoids I/O contention)
JOB_HUM=$(sbatch --parsable --dependency=afterany:$JOB_TEMP \
    scripts/slurm/train_unet_humidity.slurm)
echo "Submitted humidity:    job $JOB_HUM (after $JOB_TEMP)"

# Submit precipitation in parallel with temperature
JOB_PREC=$(sbatch --parsable scripts/slurm/train_unet_precip.slurm)
echo "Submitted precip:      job $JOB_PREC"

echo ""
echo "Monitor with:  squeue -u $USER"
echo "Check logs:    bash scripts/slurm/monitor_jobs.sh temp"
echo "Sync wandb:    wandb sync logs/wandb/  (after jobs complete)"
