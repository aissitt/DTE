#!/bin/bash
#SBATCH --job-name=bench_peek
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=24:00:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
NAME=${NAME:?set NAME, e.g. physical_det_s7}
MODE=${MODE:?set MODE=regime|phase|distance|seed}
OUT=${OUT:-${WORK}/results/peek/${NAME}_${MODE}.csv}
WEIGHTS=${WEIGHTS:-${WORK}/yolo_runs/${NAME}/weights/best.pt}
export PEEK_REPO=${PEEK_REPO:?set PEEK_REPO to a PEEK checkout}
activate "$YOLO_ENV"
start "${SCRIPTS}/peek_stability.py" "${PEEK_REPO}/peek/core.py" "${WEIGHTS}"
mkdir -p "$(dirname "${OUT}")"
rm -f "${OUT}" "${OUT}.part"
EXTRA=()
[ -n "${WEIGHTS_B:-}" ] && EXTRA=(--weights-b "${WEIGHTS_B}")
python "${SCRIPTS}/peek_stability.py" --weights "${WEIGHTS}" --model-tag "${NAME}" --mode "${MODE}" \
  --stride "${STRIDE:-1}" --out "${OUT}" "${EXTRA[@]}"
echo "End: $(date)"
