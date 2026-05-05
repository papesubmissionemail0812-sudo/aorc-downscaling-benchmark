#!/bin/bash
# Submit all 3 CGAN training jobs to SLURM.
# Temperature and precipitation run in parallel (independent).
# Humidity runs after temperature completes (same data access pattern).
#
# Usage: bash scripts/slurm/submit_all_cgan.sh

cd "$HOME/ls6/aorc_downscaling" || { echo "Project dir not found"; exit 1; }

# Verify data exists
if [ ! -d "processed" ]; then
    echo "ERROR: processed/ directory not found. Copy data first."
    exit 1
fi

# Submit temperature
JOB_TEMP=$(sbatch --parsable scripts/slurm/train_cgan_temp.slurm | grep -oE '[0-9]+' | tail -1)
echo "Submitted temperature: job $JOB_TEMP"

# Submit humidity after temperature (avoids I/O contention)
JOB_HUM=$(sbatch --parsable --dependency=afterany:$JOB_TEMP \
    scripts/slurm/train_cgan_humidity.slurm | grep -oE '[0-9]+' | tail -1)
echo "Submitted humidity:    job $JOB_HUM (after $JOB_TEMP)"

# Submit precipitation in parallel with temperature
JOB_PREC=$(sbatch --parsable scripts/slurm/train_cgan_precip.slurm | grep -oE '[0-9]+' | tail -1)
echo "Submitted precip:      job $JOB_PREC"

echo ""
echo "Monitor with:  squeue -u $USER"
echo "Check logs:    tail -f logs/cgan_temp_${JOB_TEMP}.out"
echo "Sync wandb:    wandb sync logs/wandb/  (after jobs complete)"
