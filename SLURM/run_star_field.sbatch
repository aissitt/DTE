#!/bin/bash
#SBATCH --job-name=dte_star_field
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"


BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DTE="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
OUT="${OUT:-${DTE}/Validation/results/star_field}"

# Allow per-submission tuning via env overrides (exposure/PSF are the things to eyeball).
MAG_LIMIT="${MAG_LIMIT:-7}"
EMISSION="${EMISSION:-500}"
PSF_PX="${PSF_PX:-1.5}"
BLUR_PX="${BLUR_PX:-2}"
SAMPLES="${SAMPLES:-64}"

echo "===== Star Field Validation Render ====="
echo "Start: $(date)"
echo "Host: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-?}"
echo "mag_limit=${MAG_LIMIT} emission_at_ref=${EMISSION} psf_px=${PSF_PX} blur_px=${BLUR_PX} samples=${SAMPLES}"

rm -rf "${OUT}"
mkdir -p "${OUT}"

"${BLENDER}" -b -P "${DTE}/Validation/render_star_field.py" -- \
    --out "${OUT}" \
    --mag_limit "${MAG_LIMIT}" \
    --emission_at_ref "${EMISSION}" \
    --psf_px "${PSF_PX}" \
    --blur_px "${BLUR_PX}" \
    --samples "${SAMPLES}" \
    --res 640 640 \
    --lens_mm 50 --sensor_mm 36 ${EXTRA_RENDER_ARGS}

echo "End: $(date)"
echo "===== Output ====="
ls -lh "${OUT}/frames/" 2>/dev/null || echo "No frames"
ls -lh "${OUT}"/*.json 2>/dev/null || echo "No json"
