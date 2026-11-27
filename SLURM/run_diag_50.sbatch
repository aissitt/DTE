#!/bin/bash
#SBATCH --job-name=dte_diag50
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00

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
CONFIG_FILE="${PROJECT_ROOT}/config.json"
OUTPUT_PATH="${DTE_OUTPUT_PATH:-${PROJECT_ROOT}/output_runs/diagnostics}"

# ── Job info ───────────────────────────────────────────────────────────
echo "====== Diagnostic Run (50 frames) ======"
echo "Node:   ${SLURMD_NODENAME:-$(hostname)}"
echo "Job ID: ${SLURM_JOB_ID:-N/A}"
echo "GPUs:   ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "Features: render + HILMI + depth + masks + YOLO + COCO + transforms"
echo "========================================="
echo

# ── GPU check ──────────────────────────────────────────────────────────
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
echo

# ── Run Blender / DTE (50 frames only) ────────────────────────────────
echo "===== Starting diagnostic render (50 frames) ====="
echo "Start time: $(date)"
echo

BLENDER_RC=0
"${BLENDER}" -b "${BLEND_FILE}" \
    -P "${RUN_SCRIPT}" \
    -- \
    --project_root "${PROJECT_ROOT}" \
    --config "${CONFIG_FILE}" \
    --output_path  "${OUTPUT_PATH}" \
    --frames 50 \
    --save_frames \
    --plot_orbit \
    --export_chaser_transforms \
    --export_object_transforms \
    --save_orbit_summary \
    --run || BLENDER_RC=$?

if [ "$BLENDER_RC" -ne 0 ]; then
    echo "WARNING: Blender exited with code ${BLENDER_RC} (may be non-fatal)"
fi

echo
echo "===== Diagnostic render finished ====="
echo "End time: $(date)"

# ── Quick output check ────────────────────────────────────────────────
RSO_NAME=$(python3 -c "import json,os; c=json.load(open('${CONFIG_FILE}')); o=c.get('configs',{}).get('orbit',''); print(json.load(open(os.path.join('${PROJECT_ROOT}',o)))['RSO_name'])" 2>/dev/null || echo "unknown")
SCENARIO_DIR=$(find "${OUTPUT_PATH}" -maxdepth 1 -type d -name "${RSO_NAME}_*" 2>/dev/null | sort | tail -1)
if [ -n "$SCENARIO_DIR" ]; then
    echo "Scenario: ${SCENARIO_DIR}"
    echo "--- Output dirs ---"
    ls -1 "$SCENARIO_DIR"
    echo
    for sub in chaser_images chaser_depth chaser_masks $(cd "${SCENARIO_DIR}" 2>/dev/null && ls -d hilmi_* 2>/dev/null); do
        d="${SCENARIO_DIR}/${sub}"
        if [ -d "$d" ]; then
            echo "${sub}: $(ls "$d" | wc -l) files"
        fi
    done
fi
echo "====================================="
exit 0
