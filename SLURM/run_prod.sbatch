#!/bin/bash
#SBATCH --job-name=dte_prod
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=12:00:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

set -euo pipefail

# ── Memory profiler (runs in background, logs every 30s) ──────────────
MEM_LOG="${LOG_DIR}/prod_${SLURM_JOB_ID}_mem.csv"
echo "timestamp_s,rss_mb,vms_mb,gpu_mem_used_mb,gpu_mem_total_mb" > "$MEM_LOG"
MAIN_PID=$$
(
    set +e
    START=$(date +%s)
    while true; do
        NOW=$(date +%s)
        ELAPSED=$(( NOW - START ))
        RSS=$(ps --ppid "${MAIN_PID}" -o rss= 2>/dev/null | awk '{s+=$1} END{printf "%.1f", s/1024}')
        VMS=$(ps --ppid "${MAIN_PID}" -o vsz= 2>/dev/null | awk '{s+=$1} END{printf "%.1f", s/1024}')
        GPU_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]')
        GPU_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]')
        echo "${ELAPSED},${RSS:-0},${VMS:-0},${GPU_USED:-0},${GPU_TOTAL:-0}" >> "$MEM_LOG"
        sleep 30
    done
) &
MEM_PID=$!
trap 'kill $MEM_PID 2>/dev/null; wait $MEM_PID 2>/dev/null || true' EXIT

# ── X11 libs for headless compute nodes ────────────────────────────────

# ── Paths ──────────────────────────────────────────────────────────────
BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLEND_FILE="${PROJECT_ROOT}/Scene/programmatic_setup.blend"
RUN_SCRIPT="${PROJECT_ROOT}/Scene/run.py"
CONFIG_FILE="${CONFIG_OVERRIDE:-${PROJECT_ROOT}/config.json}"
# Derive orbit config from the config file's "configs.orbit" field
ORBIT_CONFIG=$(python3 -c "
import json,os
cfg=json.load(open('${CONFIG_FILE}'))
orb=cfg.get('configs',{}).get('orbit','configs/orbit_config.json')
print(os.path.join('${PROJECT_ROOT}',orb))
" 2>/dev/null || echo "${PROJECT_ROOT}/configs/orbit_config.json")
OUTPUT_PATH="${DTE_OUTPUT_PATH:-${PROJECT_ROOT}/output_runs/rpo}"

# ── Read key values from orbit config for display ─────────────────────
RSO_NAME=$(python3 -c "import json; print(json.load(open('${ORBIT_CONFIG}'))['RSO_name'])" 2>/dev/null || echo "unknown")
ORBIT_TYPE=$(python3 -c "import json; print(json.load(open('${ORBIT_CONFIG}'))['inspection_orbit'])" 2>/dev/null || echo "unknown")
ATTITUDE=$(python3 -c "import json; print(json.load(open('${ORBIT_CONFIG}')).get('rso_attitude_mode','lvlh'))" 2>/dev/null || echo "unknown")
DELTA_X=$(python3 -c "import json; print(json.load(open('${ORBIT_CONFIG}'))['delta_x'])" 2>/dev/null || echo "unknown")

# ── Job info ───────────────────────────────────────────────────────────
echo "====== Production Run ======"
echo "Node:        ${SLURMD_NODENAME:-$(hostname)}"
echo "Job ID:      ${SLURM_JOB_ID:-N/A}"
echo "GPUs (Slurm): ${SLURM_JOB_GPUS:-N/A}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
echo ""
echo "Config:      ${CONFIG_FILE}"
echo "RSO:         ${RSO_NAME}"
echo "Frames:      auto (0.2 fps x orbit period)"
echo "Orbit:       ${ORBIT_TYPE}"
echo "Delta-x:     ${DELTA_X} m"
echo "Features:    render + HILMI + masks + YOLO + COCO + transforms + videos"
echo "Eclipse:     filter ON"
echo "Attitude:    ${ATTITUDE}"
echo "BRDF:        ON"
echo "Output:      ${OUTPUT_PATH}"
echo "=============================="
echo

# ── GPU / OptiX check ─────────────────────────────────────────────────
echo "===== nvidia-smi ====="
nvidia-smi
echo

CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '[:space:]')
if [ -z "$CC" ]; then
    echo "ERROR: Could not query GPU compute capability."
    exit 1
fi
CC_MAJOR="${CC%%.*}"
if [ "$CC_MAJOR" -ge 5 ]; then
    echo "GPU compute capability ${CC} — OptiX supported."
else
    echo "ERROR: GPU compute capability ${CC} is below 5.0 — OptiX not supported."
    exit 1
fi
echo

# ── Run Blender / DTE ─────────────────────────────────────────────────
echo "===== Starting production render ====="
echo "Blender:      ${BLENDER}"
echo "Project root: ${PROJECT_ROOT}"
echo "Output path:  ${OUTPUT_PATH}"
echo "Start time:   $(date)"
echo

BLENDER_RC=0
"${BLENDER}" -b "${BLEND_FILE}" \
    -P "${RUN_SCRIPT}" \
    -- \
    --project_root "${PROJECT_ROOT}" \
    --config "${CONFIG_FILE}" \
    --output_path  "${OUTPUT_PATH}" \
    --save_frames \
    --plot_orbit \
    --export_chaser_transforms \
    --export_object_transforms \
    --save_orbit_summary \
    --run || BLENDER_RC=$?

if [ "$BLENDER_RC" -ne 0 ]; then
    echo "WARNING: Blender exited with code ${BLENDER_RC} (may be non-fatal)"
fi

# ── Memory summary ─────────────────────────────────────────────────────
echo
echo "===== Memory usage summary ====="
echo "SLURM requested: ${SLURM_MEM_PER_NODE:-?} MB"
echo "Profiler log:    ${MEM_LOG}"
if [ -f "$MEM_LOG" ]; then
    PEAK_RSS=$(awk -F, 'NR>1 && $2+0>0 {if($2>m) m=$2} END{printf "%.0f", m}' "$MEM_LOG")
    PEAK_GPU=$(awk -F, 'NR>1 && $4+0>0 {if($4>m) m=$4} END{printf "%.0f", m}' "$MEM_LOG")
    GPU_TOTAL=$(awk -F, 'NR==2{print $5}' "$MEM_LOG")
    echo "Peak host RAM (RSS): ${PEAK_RSS} MB"
    echo "Peak GPU VRAM:       ${PEAK_GPU} / ${GPU_TOTAL} MB"
fi
SACCT_RSS=$(sacct -j "${SLURM_JOB_ID}" --format=MaxRSS --noheader 2>/dev/null | tr -d '[:space:]' | head -1)
if [ -n "${SACCT_RSS}" ]; then
    echo "SLURM MaxRSS:        ${SACCT_RSS}"
fi
echo "================================="

# ── Output verification ───────────────────────────────────────────────
echo
echo "===== Output verification ====="
SCENARIO_DIR=$(find "${OUTPUT_PATH}" -maxdepth 1 -type d -name "${RSO_NAME}_*" -newer "${CONFIG_FILE}" 2>/dev/null | sort | tail -1)
if [ -n "$SCENARIO_DIR" ]; then
    echo "Scenario folder: ${SCENARIO_DIR}"
    echo
    echo "--- Directory tree (depth 1) ---"
    ls -1 "$SCENARIO_DIR"
    echo
    echo "--- Images ---"
    for subdir in chaser_images $(cd "${SCENARIO_DIR}" 2>/dev/null && ls -d hilmi_*_images 2>/dev/null); do
        d="${SCENARIO_DIR}/${subdir}"
        if [ -d "$d" ]; then
            COUNT=$(find "$d" -maxdepth 1 -name "*.png" 2>/dev/null | wc -l)
            echo "${subdir}: ${COUNT} frames"
        else
            echo "${subdir}: MISSING"
        fi
    done
    echo
    echo "--- Masks ---"
    for subdir in chaser_masks $(cd "${SCENARIO_DIR}" 2>/dev/null && ls -d hilmi_*_masks 2>/dev/null); do
        d="${SCENARIO_DIR}/${subdir}"
        if [ -d "$d" ]; then
            COUNT=$(find "$d" -maxdepth 1 -name "*.png" 2>/dev/null | wc -l)
            echo "${subdir}: ${COUNT} masks"
        else
            echo "${subdir}: MISSING"
        fi
    done
    echo
    echo "--- Transforms ---"
    for subdir in $(cd "${SCENARIO_DIR}" 2>/dev/null && ls -d hilmi_*_transforms 2>/dev/null); do
        d="${SCENARIO_DIR}/${subdir}"
        if [ -d "$d" ]; then
            COUNT=$(find "$d" -maxdepth 1 -name "*.json" 2>/dev/null | wc -l)
            echo "${subdir}: ${COUNT} files"
        else
            echo "${subdir}: MISSING"
        fi
    done
    echo "chaser transforms (root):"
    find "$SCENARIO_DIR" -maxdepth 1 -name "transforms_*.json" -o -name "object_transforms_*.json" 2>/dev/null | sort
    echo
    echo "--- Annotation labels ---"
    for ann_prefix in chaser $(cd "${SCENARIO_DIR}" 2>/dev/null && ls -d hilmi_*_annotations 2>/dev/null | sed "s/_annotations$//"); do
        ANN_DIR="${SCENARIO_DIR}/${ann_prefix}_annotations"
        if [ -d "$ANN_DIR" ]; then
            echo "${ann_prefix}_annotations:"
            for lbl_dir in labels_det_grouped labels_seg_grouped; do
                d="${ANN_DIR}/${lbl_dir}"
                if [ -d "$d" ]; then
                    COUNT=$(find "$d" -maxdepth 1 -name "*.txt" 2>/dev/null | wc -l)
                    echo "  ${lbl_dir}: ${COUNT} label files"
                else
                    echo "  ${lbl_dir}: MISSING"
                fi
            done
            [ -f "${ANN_DIR}/classes_grouped.txt" ] && echo "  classes: $(cat "${ANN_DIR}/classes_grouped.txt" | tr '\n' ', ')"
        else
            echo "${ann_prefix}_annotations: MISSING"
        fi
    done
    echo
    echo "--- Videos ---"
    find "$SCENARIO_DIR" -maxdepth 1 -name "*.mp4" 2>/dev/null | sort
    echo
    echo "--- JSON/CSV outputs ---"
    find "$SCENARIO_DIR" -maxdepth 2 \( -name "*.json" -o -name "*.csv" \) 2>/dev/null | sort
else
    echo "WARNING: No ${RSO_NAME} scenario folder found under ${OUTPUT_PATH}"
fi
echo "================================="

echo
echo "===== Production render finished ====="
echo "End time: $(date)"
exit 0
