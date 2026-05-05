#!/bin/bash
# Submit all 3 CorrDiff training jobs (all variables, all scales).
# Usage: bash scripts/slurm/submit_all_corrdiff.sh

cd "$HOME/ls6/aorc_downscaling" || { echo "Project dir not found"; exit 1; }

if [ ! -d "processed" ]; then
    echo "ERROR: processed/ directory not found. Copy data first."
    exit 1
fi

JOB_TEMP=$(sbatch --parsable scripts/slurm/train_corrdiff_temp.slurm)
echo "Submitted temp:     job $JOB_TEMP"

JOB_PREC=$(sbatch --parsable scripts/slurm/train_corrdiff_precip.slurm)
echo "Submitted precip:   job $JOB_PREC"

JOB_HUM=$(sbatch --parsable scripts/slurm/train_corrdiff_humidity.slurm)
echo "Submitted humidity: job $JOB_HUM"

echo ""
echo "Monitor with:  squeue -u $USER"
echo "Check logs:    tail -f logs/corrdiff_temp_${JOB_TEMP}.out"
echo "Per-scale logs: logs/corrdiff_{var}_{scale}_<jobid>.log"
