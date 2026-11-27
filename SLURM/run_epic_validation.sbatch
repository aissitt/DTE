#!/bin/bash
#SBATCH --job-name=dte_epic_val
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

set -euo pipefail

# ── X11 libs for headless compute nodes ────────────────────────────────

# ── Paths ──────────────────────────────────────────────────────────────
BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLEND_FILE="${PROJECT_ROOT}/Scene/programmatic_setup.blend"
RENDER_SCRIPT="${PROJECT_ROOT}/Validation/render_epic_match.py"
METADATA="${PROJECT_ROOT}/Validation/epic_cache/metadata.json"
RESOLUTION="${RESOLUTION:-1024}"
ABLATION="${ABLATION:-hapke_full}"
HIDE_ATMO="${HIDE_ATMO:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/Validation/results/${ABLATION}}"
BLENDER_PY="${DTE_BLENDER_PYTHON:-$(dirname "$BLENDER")/4.3/python/bin/python3.11}"
CLOUD_DIR="${CLOUD_DIR:-}"
ATMO_FLAG=()
if [ "${HIDE_ATMO}" = "1" ]; then ATMO_FLAG=(--hide_atmo); fi
CLOUD_FLAG=()
if [ -n "${CLOUD_DIR}" ]; then CLOUD_FLAG=(--cloud_dir "${CLOUD_DIR}"); fi

# ── Job info ───────────────────────────────────────────────────────────
echo "====== EPIC Validation Render ======"
echo "Node:       ${SLURMD_NODENAME:-$(hostname)}"
echo "Job ID:     ${SLURM_JOB_ID:-N/A}"
echo "GPUs:       ${SLURM_JOB_GPUS:-N/A}"
echo "CUDA:       ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo ""
echo "Metadata:   ${METADATA}"
echo "Output:     ${OUTPUT_DIR}"
echo "Resolution: ${RESOLUTION}"
echo "Ablation:   ${ABLATION}"
echo "Hide Atmo:  ${HIDE_ATMO}"
echo "Cloud dir:  ${CLOUD_DIR:-<default texture>}"
echo "======================================"
echo

# ── GPU check ──────────────────────────────────────────────────────────
echo "===== nvidia-smi ====="
nvidia-smi
echo

# ── Run Blender with EPIC render script ────────────────────────────────
sleep 120
md5sum "${RENDER_SCRIPT}" "${PROJECT_ROOT}"/Scene/*.py "${PROJECT_ROOT}"/Shaders/*.osl
rm -rf "${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}"

echo "===== Starting EPIC-matched render ====="
echo "Start time: $(date)"
echo

BLENDER_RC=0
"${BLENDER}" -b "${BLEND_FILE}" \
    -P "${RENDER_SCRIPT}" \
    -- \
    --metadata "${METADATA}" \
    --output_dir "${OUTPUT_DIR}" \
    --resolution "${RESOLUTION}" \
    --ablation "${ABLATION}" \
    "${ATMO_FLAG[@]}" \
    "${CLOUD_FLAG[@]}" \
    --project_root "${PROJECT_ROOT}" || BLENDER_RC=$?

echo
echo "Blender exit code: ${BLENDER_RC}"
echo "End time: $(date)"

if [ "$BLENDER_RC" -ne 0 ]; then
    echo "WARNING: Blender exited with code ${BLENDER_RC}"
fi

# ── Metrics against the EPIC images ────────────────────────────────────
echo
echo "===== Metrics ====="
"${BLENDER_PY}" "${PROJECT_ROOT}/Validation/compare_metrics.py" \
    --reference "${PROJECT_ROOT}/Validation/epic_cache/images" \
    --synthetic "${OUTPUT_DIR}" \
    --metadata "${METADATA}" \
    --output "${OUTPUT_DIR}/metrics.json" || echo "WARNING: metrics failed"

# ── List outputs ───────────────────────────────────────────────────────
echo
echo "===== Output files ====="
ls -lh "${OUTPUT_DIR}"/ 2>/dev/null || echo "No output directory found"
echo
echo "Done."
