#!/bin/bash
#SBATCH --job-name=bench_hloc
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
export HLOC_REPO=${HLOC_REPO:?set HLOC_REPO to a patched Hierarchical-Localization checkout}
MANIFEST=${MANIFEST:-${WORK}/manifests/hloc_test.txt}
OUTPUTS_ROOT=${OUTPUTS_ROOT:-${WORK}/hloc/run1}
STAGE_ROOT=${STAGE_ROOT:-${WORK}/hloc_stage/run1}
TASK_ID=${SLURM_ARRAY_TASK_ID:?submit as an array over the manifest lines}
DATASET_DIR=$(sed -n "$((TASK_ID + 1))p" "$MANIFEST")
if [ -z "$DATASET_DIR" ] || [ ! -d "$DATASET_DIR/chaser_images" ]; then
  echo "[ERROR] Task ${TASK_ID}: invalid dataset dir '${DATASET_DIR}'" >&2
  exit 1
fi
DATASET_NAME=$(basename "$DATASET_DIR")
REGIME=$(basename "$(dirname "$(dirname "$DATASET_DIR")")")
STAGE="${STAGE_ROOT}/${REGIME}"
OUTPUTS_BASE="${OUTPUTS_ROOT}/${REGIME}"
activate "$HLOC_ENV"
export PYTHONPATH="${HLOC_REPO}:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1
start "${BENCH_DIR}/hloc/run.py" "$MANIFEST"
echo "Dataset ${DATASET_DIR}  regime ${REGIME}  outputs ${OUTPUTS_BASE}/${DATASET_NAME}"
rm -rf "${OUTPUTS_BASE:?}/${DATASET_NAME}" "${STAGE:?}/${DATASET_NAME}"
mkdir -p "${STAGE}/${DATASET_NAME}" "${OUTPUTS_BASE}"
ln -s "${DATASET_DIR}/chaser_images" "${STAGE}/${DATASET_NAME}/images"
RAW_IMAGES=$(find "${DATASET_DIR}/chaser_images" -maxdepth 1 -name "*.png" | wc -l)
MAPPER_OPTIONS='{"init_max_error": 1, "init_min_tri_angle": 12, "max_model_overlap": 2, "ba_local_max_num_iterations": 10}'
ARGS=(--root-dir "$STAGE" --outputs-root "$OUTPUTS_BASE" --extractor superpoint_aachen --matcher NN-mutual
      --fallbacks 30,60,100 --mapper-options "$MAPPER_OPTIONS" --datasets "$DATASET_NAME")
[ -n "${SEQ_WINDOW:-}" ] && ARGS+=(--sequential-window "$SEQ_WINDOW")
cd "$HLOC_REPO"
set +e
python "${BENCH_DIR}/hloc/run.py" "${ARGS[@]}"
RC=$?
set -e
IMAGES_BIN="${OUTPUTS_BASE}/${DATASET_NAME}/sparse/0/images.bin"
if [ "$RC" -eq 0 ] && [ -f "$IMAGES_BIN" ]; then
  python -c "import struct,sys; f=open(sys.argv[1],'rb'); print('[METRICS] ${DATASET_NAME} raw=${RAW_IMAGES} registered=%d' % struct.unpack('<Q', f.read(8))[0])" "$IMAGES_BIN"
else
  echo "[METRICS] ${DATASET_NAME} raw=${RAW_IMAGES} registered=FAILED"
fi
echo "Task ${TASK_ID} (${DATASET_NAME}) finished $(date) rc=$RC"
exit $RC
