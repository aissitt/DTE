#!/bin/bash
#SBATCH --job-name=bench_3dgs
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-12:00:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
GS_REPO=${GS_REPO:?set GS_REPO to a gaussian-splatting checkout}
MANIFEST=${MANIFEST:?set MANIFEST to a splat manifest}
RUNS_ROOT=${RUNS_ROOT:?set RUNS_ROOT}
ITERS=${ITERS:-30000}
TASK_ID=${SLURM_ARRAY_TASK_ID:?submit as an array over the manifest lines}
SCENE_DIR=$(sed -n "$((TASK_ID + 1))p" "$MANIFEST")
SCENE_NAME=$(basename "$SCENE_DIR")
REGIME=$(basename "$(dirname "$SCENE_DIR")")
OUTPUT_DIR="${RUNS_ROOT}/${REGIME}/${SCENE_NAME}"
if [ ! -d "${SCENE_DIR}/sparse/0" ]; then
  echo "[ERROR] Task ${TASK_ID}: missing sparse/0 in ${SCENE_DIR}" >&2
  exit 1
fi
activate "$GS_ENV"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
start "$MANIFEST" "${GS_REPO}/train.py" "${GS_REPO}/render.py" "${GS_REPO}/metrics.py"
echo "Scene ${SCENE_DIR}  output ${OUTPUT_DIR}  iterations ${ITERS}"
python -c "import torch; torch.zeros(1).cuda()"
rm -rf "${OUTPUT_DIR}"
mkdir -p "$OUTPUT_DIR"
cd "$GS_REPO"
TEST_ITERS="${ITERS}"
[ "${ITERS}" -gt 7000 ] && TEST_ITERS="7000 ${ITERS}"
python train.py -s "$SCENE_DIR" -m "$OUTPUT_DIR" --eval --iterations "${ITERS}" --port $((RANDOM + 10000)) \
  --test_iterations ${TEST_ITERS} --save_iterations ${TEST_ITERS}
python render.py -m "$OUTPUT_DIR" --skip_train
python metrics.py -m "$OUTPUT_DIR"
cat "${OUTPUT_DIR}/results.json"
echo "Task ${TASK_ID} (${SCENE_NAME}) done $(date)"
