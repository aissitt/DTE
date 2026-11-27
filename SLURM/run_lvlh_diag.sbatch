#!/bin/bash
#SBATCH --job-name=dte_lvlh_diag
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

set -euo pipefail

# ── X11 libs for headless compute nodes ────────────────────────────────

# ── Paths ──────────────────────────────────────────────────────────────
BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLEND_FILE="${PROJECT_ROOT}/Scene/programmatic_setup.blend"
DIAG_SCRIPT="${PROJECT_ROOT}/Scene/run_lvlh_diag.py"

# ── Job info ───────────────────────────────────────────────────────────
echo "====== LVLH Diagnostics ======"
echo "Node:   ${SLURMD_NODENAME:-$(hostname)}"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "GPUs:   ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "=============================="
echo

# ── GPU check ──────────────────────────────────────────────────────────
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
echo

# ── Run Blender → scene setup + LVLH diagnostics ──────────────────────
echo "===== Starting LVLH diagnostics ====="
"${BLENDER}" -b "${BLEND_FILE}" \
    -P "${DIAG_SCRIPT}" \
    -- \
    --project_root "${PROJECT_ROOT}"

echo
echo "===== LVLH diagnostics finished ====="
echo "Plots: ${PROJECT_ROOT}/Scene/Diagnostics/"
