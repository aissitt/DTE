#!/bin/bash
#SBATCH --job-name=dte_sweep
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=12:00:00

# Usage:
#   1. python3 DTE/SLURM/generate_sweep.py
#   2. sbatch --array=0-287%8 DTE/SLURM/run_sweep.sbatch
#
# %8 limits to 8 concurrent tasks. Adjust as needed.

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

set -euo pipefail

# ── X11 libs for headless compute nodes ────────────────────────────────

# ── Paths ──────────────────────────────────────────────────────────────
BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLEND_FILE="${PROJECT_ROOT}/Scene/programmatic_setup.blend"
RUN_SCRIPT="${PROJECT_ROOT}/Scene/run.py"
PY="${DTE_PYTHON:-python3}"
MANIFEST="${MANIFEST:-${PROJECT_ROOT}/SLURM/sweep_manifest.json}"

TASK_ID=${SLURM_ARRAY_TASK_ID}

# ── Read task config from manifest ─────────────────────────────────────
CONFIG_FILE=$("$PY" -c "
import json, sys
manifest = json.load(open('${MANIFEST}'))
if ${TASK_ID} >= len(manifest):
    print('ERROR: task_id ${TASK_ID} out of range', file=sys.stderr)
    sys.exit(1)
task = manifest[${TASK_ID}]
print(task['config_path'])
")

DESCRIPTION=$("$PY" -c "
import json
manifest = json.load(open('${MANIFEST}'))
print(manifest[${TASK_ID}]['description'])
")

# ── Job info ───────────────────────────────────────────────────────────
echo "====== DTE Sweep Task ${TASK_ID} ======"
echo "Description: ${DESCRIPTION}"
echo "Config:      ${CONFIG_FILE}"
echo "Node:        ${SLURMD_NODENAME:-$(hostname)}"
echo "Job ID:      ${SLURM_JOB_ID:-N/A} (array ${SLURM_ARRAY_JOB_ID:-N/A})"
echo "GPUs:        ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "======================================="
echo

# ── GPU check ──────────────────────────────────────────────────────────
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader || true
echo

# ── Run Blender / DTE ──────────────────────────────────────────────────
sleep 120
md5sum "${RUN_SCRIPT}" "${PROJECT_ROOT}"/Scene/*.py "${PROJECT_ROOT}"/Shaders/*.osl "${CONFIG_FILE}"

echo "===== Starting sweep task ${TASK_ID} ====="
echo "Start time: $(date)"
echo

BLENDER_RC=0
"${BLENDER}" -b "${BLEND_FILE}" \
    -P "${RUN_SCRIPT}" \
    -- \
    --project_root "${PROJECT_ROOT}" \
    --config "${CONFIG_FILE}" \
    --save_frames \
    --export_chaser_transforms \
    --export_object_transforms \
    --run || BLENDER_RC=$?

if [ "$BLENDER_RC" -ne 0 ]; then
    echo "WARNING: Blender exited with code ${BLENDER_RC} (may be non-fatal)"
fi

echo
echo "===== Sweep task ${TASK_ID} finished ====="
echo "Description: ${DESCRIPTION}"
echo "End time: $(date)"
echo "==========================================="
exit 0
