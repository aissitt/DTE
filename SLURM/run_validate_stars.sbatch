#!/bin/bash
#SBATCH --job-name=dte_star_val
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

DTE="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
PY="${DTE_BLENDER_PYTHON:-$(ls "$(dirname "$BLENDER")"/4.*/python/bin/python3.* 2>/dev/null | head -1)}"
INDIR="${INDIR:-${DTE}/Validation/results/star_field}"

echo "===== Star Attitude Validation ====="
echo "Start: $(date)  host: $(hostname)  indir: ${INDIR}"

"${PY}" "${DTE}/Validation/validate_star_attitude.py" --indir "${INDIR}" --overlay ${EXTRA_ARGS}

echo "End: $(date)"
