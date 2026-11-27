#!/bin/bash
#SBATCH --job-name=bench_gscollect
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
PY=$(env_python "$YOLO_ENV")
MANIFEST=${MANIFEST:?}
RUNS_ROOT=${RUNS_ROOT:?}
OUT=${OUT:?}
start "${SCRIPTS}/collect_3dgs.py"
cd "${SCRIPTS}"
rm -f "$OUT"
"$PY" collect_3dgs.py --manifest "$MANIFEST" --runs-root "$RUNS_ROOT" --out "$OUT" --iteration "ours_${ITERS:-30000}"
cat "$OUT"
