#!/bin/bash
#SBATCH --job-name=replot_colors
#SBATCH --output=logs/replot_colors_%j.out
#SBATCH --error=logs/replot_colors_%j.err
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --account=YOUR_ALLOCATION
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your@email.com

PROJECT_DIR="$WORK/aorc_downscaling"
CONDA_ENV="downscaling_kernel"

source "${CONDA_PREFIX:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

echo "=== Replotting from CSV (no GPU): $(date) ==="

for VAR in temp humidity; do
    CSV="eval_results/compare_${VAR}_ood_metrics.csv"
    if [ ! -f "$CSV" ]; then
        echo "WARNING: $CSV not found, skipping $VAR"
        continue
    fi
    echo "--- Replotting $VAR from $CSV ---"
    python scripts/evaluate.py \
        --compare-variable "$VAR" \
        --compare-split test_ood \
        --compare-prefix "compare_${VAR}_ood" \
        --device cpu \
        --plot-from-csv "$CSV"
    echo "--- Done $VAR: $(date) ---"
done

echo "=== All done: $(date) ==="
