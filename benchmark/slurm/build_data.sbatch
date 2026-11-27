#!/bin/bash
#SBATCH --job-name=bench_build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
PY=$(env_python "$YOLO_ENV")
YOLO_OUT=${YOLO_OUT:-${WORK}/yolo}
start "${SCRIPTS}/common.py" "${SCRIPTS}/make_manifests.py" "${SCRIPTS}/build_yolo_data.py"
cd "${SCRIPTS}"
MM_ARGS=()
[ -n "${EXPECT:-}" ] && MM_ARGS+=(--expect "${EXPECT}")
[ -n "${EXPECT_ROB:-}" ] && MM_ARGS+=(--expect-robustness "${EXPECT_ROB}")
[ "${SPLIT_CHECK:-1}" = "0" ] && MM_ARGS+=(--no-split-check)
"$PY" make_manifests.py "${MM_ARGS[@]}"
rm -rf "${YOLO_OUT}"
"$PY" build_yolo_data.py --out "${YOLO_OUT}"
for d in "${YOLO_OUT}"/*/det "${YOLO_OUT}"/*/seg; do
  [ -d "$d" ] || continue
  echo "$d train=$(ls $d/train/images | wc -l) val=$(ls $d/val/images | wc -l) train_labels=$(ls $d/train/labels | wc -l)"
done
echo "test_index rows: $(($(wc -l < ${YOLO_OUT}/test_index.csv) - 1))"
echo "End: $(date)"
