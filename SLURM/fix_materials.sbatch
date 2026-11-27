#!/bin/bash
#SBATCH --job-name=fix_mats
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --nodelist=gpu11
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

set -euo pipefail


BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
SCRIPT="${PROJECT_ROOT}/Scene/fix_segmented_materials.py"

echo "====== Fix Segmented Materials ======"
echo "Node: ${SLURMD_NODENAME:-$(hostname)}"
echo

echo "--- Before fix ---"
ls -lh "${PROJECT_ROOT}/CAD/segmented/"*.glb 2>/dev/null || echo "(no .glb files)"
echo

# Fix all satellites (pass -- --sat Jason-1 for one, or -- --dry-run to preview)
"${BLENDER}" -b -P "${SCRIPT}" -- "$@"

echo
echo "--- After fix ---"
ls -lh "${PROJECT_ROOT}/CAD/segmented/"*.glb 2>/dev/null || echo "(no .glb files)"

echo
echo "====== Fix complete ======"
