#!/bin/bash
#SBATCH --job-name=bench_yeval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
REGIME=${REGIME:?set REGIME}
TASK=${TASK:?set TASK=det|seg}
EVAL_TASK=det
[ "$TASK" != "det" ] && EVAL_TASK=seg
SEED=${SEED:-7}
YOLO_DATA=${YOLO_DATA:-${WORK}/yolo}
NAME=${NAME:-${REGIME}_${TASK}_s${SEED}}
WEIGHTS=${WEIGHTS:-${WORK}/yolo_runs/${NAME}/weights/best.pt}
OUTDIR=${OUTDIR:-${WORK}/results/yolo}
activate "$YOLO_ENV"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
start "${SCRIPTS}/eval_yolo.py" "${SCRIPTS}/common.py" "${WEIGHTS}" "${YOLO_DATA}/test_index.csv"
mkdir -p "${OUTDIR}"
rm -f "${OUTDIR}/${NAME}.csv" "${OUTDIR}/${NAME}_preds.json"
cd "${SCRIPTS}"
ARGS=(--weights "${WEIGHTS}" --task "${EVAL_TASK}" --index "${YOLO_DATA}/test_index.csv" --model-tag "${NAME}"
      --out "${OUTDIR}/${NAME}.csv" --pred-out "${OUTDIR}/${NAME}_preds.json" --batch "${BATCH:-32}")
[ -n "${SETS:-}" ] && ARGS+=(--sets ${SETS})
python eval_yolo.py "${ARGS[@]}"
echo "End: $(date)"
