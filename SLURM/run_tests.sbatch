#!/bin/bash
#SBATCH --job-name=dte_tests
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

set -uo pipefail


BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PYTHON="${DTE_PYTHON:-${PYTHON:-python3}}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLEND_FILE="${PROJECT_ROOT}/Scene/programmatic_setup.blend"
TOTAL_FRAMES="${TOTAL_FRAMES:-10}"
export DTE_TEST_OUTPUT="${DTE_TEST_OUTPUT:-${LOG_DIR}/test_output_${SLURM_JOB_ID:-local}}"
mkdir -p "${DTE_TEST_OUTPUT}"

echo "====== DTE test suite ======"
echo "Node:    ${SLURMD_NODENAME:-$(hostname)}"
echo "Job ID:  ${SLURM_JOB_ID:-N/A}"
echo "Repo:    ${PROJECT_ROOT}"
echo "Commit:  $(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "============================"

status=0

echo
echo "===== test_lvlh_frame ====="
"${PYTHON}" "${PROJECT_ROOT}/Scene/tests/test_lvlh_frame.py" || status=1

echo
echo "===== test_dte_cli ====="
"${PYTHON}" "${PROJECT_ROOT}/Scene/tests/test_dte_cli.py" || status=1

echo
echo "===== test_camera_transforms ====="
"${BLENDER}" -b "${BLEND_FILE}" \
    --python-exit-code 1 \
    -P "${PROJECT_ROOT}/Scene/tests/test_camera_transforms.py" \
    -- --total-frames "${TOTAL_FRAMES}" || status=1

echo
echo "===== test_pointing_error ====="
"${BLENDER}" -b \
    --python-exit-code 1 \
    -P "${PROJECT_ROOT}/Scene/tests/test_pointing_error.py" || status=1

echo
if [ "${status}" -eq 0 ]; then
    echo "ALL TESTS PASSED"
else
    echo "TESTS FAILED"
fi
exit "${status}"
