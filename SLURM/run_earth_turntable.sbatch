#!/bin/bash
#SBATCH --job-name=dte_earth_tt
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00

set -euo pipefail


BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
FFMPEG="${FFMPEG:-ffmpeg}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLEND_FILE="${PROJECT_ROOT}/Scene/programmatic_setup.blend"
SCRIPT="${PROJECT_ROOT}/Validation/render_earth_turntable.py"
OUT="${OUT:-${PROJECT_ROOT}/output_runs/earth_turntable}"
FRAMES="${FRAMES:-120}"
MODES="${MODES:-spin orbit}"

sleep 120
md5sum "${SCRIPT}" "${PROJECT_ROOT}/Scene/shaders.py" "${PROJECT_ROOT}"/Shaders/earth_*
echo "Node: ${SLURMD_NODENAME:-$(hostname)}  Job: ${SLURM_JOB_ID:-N/A}  Out: ${OUT}"
nvidia-smi -L

for MODE in ${MODES}; do
    echo "===== ${MODE} start $(date) ====="
    "${BLENDER}" -b "${BLEND_FILE}" --python-exit-code 1 -P "${SCRIPT}" -- \
        --project_root "${PROJECT_ROOT}" --output_dir "${OUT}" \
        --mode "${MODE}" --frames "${FRAMES}"
    "${FFMPEG}" -y -loglevel error -framerate 24 -i "${OUT}/${MODE}/frame_%04d.png" \
        -c:v libx264 -pix_fmt yuv420p -crf 16 "${OUT}/earth_${MODE}.mp4"
    "${FFMPEG}" -y -loglevel error -i "${OUT}/${MODE}/frame_%04d.png" \
        -vf "select='not(mod(n\,10))',scale=480:-1,tile=4x3" -frames:v 1 "${OUT}/earth_${MODE}_sheet.png"
    echo "===== ${MODE} done $(date) ====="
done

ls -lh "${OUT}"
