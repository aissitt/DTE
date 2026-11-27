#!/bin/bash
#SBATCH --job-name=bench_yolo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
REGIME=${REGIME:?set REGIME=physical|heuristic}
TASK=${TASK:?set TASK=det|seg}
YOLO_DATA=${YOLO_DATA:-${WORK}/yolo}
RUNS=${RUNS:-${WORK}/yolo_runs}
EPOCHS=${EPOCHS:-500}
PATIENCE=${PATIENCE:-50}
SEED=${SEED:-7}
NAME=${NAME:-${REGIME}_${TASK}_s${SEED}}
if [ "$TASK" = "det" ]; then
  MODEL=${MODEL:-yolo26s.yaml}; YTASK=detect; OPT=MuSGD; LR0=0.01; MOM=0.75; BATCH=${BATCH:-32}
else
  MODEL=${MODEL:-yolo26s-seg.yaml}; YTASK=segment; OPT=Adam; LR0=0.001; MOM=0.5; BATCH=${BATCH:-16}
fi
activate "$YOLO_ENV"
start "${YOLO_DATA}/${REGIME}/${TASK}/data.yaml"
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA device'; print(torch.cuda.get_device_name(0))"
echo "train images: $(ls ${YOLO_DATA}/${REGIME}/${TASK}/train/images | wc -l)  val: $(ls ${YOLO_DATA}/${REGIME}/${TASK}/val/images | wc -l)"
echo "model=${MODEL} epochs=${EPOCHS} patience=${PATIENCE} batch=${BATCH} opt=${OPT} seed=${SEED}"
mkdir -p "${RUNS}" "${WORK}/weights"
cd "${WORK}/weights"
if [ "${RESUME:-0}" = "1" ]; then
  LAST="${RESUME_FROM:-${RUNS}/${NAME}/weights/last.pt}"
  echo "resuming from ${LAST}"
  python - "${LAST}" <<'PY'
import sys
import torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
sd = ck["ema"].float().state_dict()
bad = [k for k, v in sd.items() if v.is_floating_point() and not torch.isfinite(v).all()]
print("checkpoint epoch", ck["epoch"], "best_fitness", ck.get("best_fitness"), "non-finite tensors", len(bad))
assert not bad, bad[:5]
assert ck.get("optimizer") is not None, "no optimizer state"
PY
  python -c "from ultralytics import YOLO; YOLO('${LAST}').train(resume=True)"
  ls -la "${RUNS}/${NAME}/weights"
  echo "End: $(date)"
  exit 0
fi
rm -rf "${RUNS}/${NAME}"
python - <<PY
from ultralytics import YOLO
YOLO("${MODEL}").train(
    data="${YOLO_DATA}/${REGIME}/${TASK}/data.yaml", project="${RUNS}", name="${NAME}", task="${YTASK}",
    imgsz=640, epochs=${EPOCHS}, patience=${PATIENCE}, seed=${SEED}, batch=${BATCH}, optimizer="${OPT}",
    lr0=${LR0}, momentum=${MOM}, weight_decay=0.0005, workers=8, cache=False, augment=False,
    exist_ok=True, plots=True)
PY
ls -la "${RUNS}/${NAME}/weights"
echo "End: $(date)"
