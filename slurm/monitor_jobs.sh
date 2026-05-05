#!/bin/bash
# Check training progress for a given variable.
# Usage: bash scripts/slurm/monitor_jobs.sh [temp|humidity|precip]

VAR="${1:-temp}"
LOG_DIR="${HOME}/ls6/aorc_downscaling/logs"

echo "=== U-Net training progress: $VAR ==="
echo "=== $(date) ==="
echo ""

for SCALE in 2 4 8 16 32; do
    LOG=$(ls -t "$LOG_DIR"/unet_${VAR}_${SCALE}x_*.log 2>/dev/null | head -1)
    if [ -n "$LOG" ]; then
        echo "--- ${SCALE}x ($(basename "$LOG")) ---"
        # Show last epoch info and any error
        grep -E "(Epoch|avg_loss|Val metrics|ERROR|Traceback)" "$LOG" | tail -5
        echo ""
    else
        echo "--- ${SCALE}x: no log found ---"
        echo ""
    fi
done

echo "=== SLURM queue ==="
squeue -u "$USER" --format="%.10i %.15j %.8T %.10M %.6D %R" 2>/dev/null || echo "(not on login node)"
