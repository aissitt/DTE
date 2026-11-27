#!/bin/bash
#SBATCH --job-name=bench_gtcolmap
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
PY=$(env_python "$YOLO_ENV")
RADIUS=${RADIUS:?set RADIUS to the test RSO bounding radius in m}
start "${SCRIPTS}/gt_colmap.py"
cd "${SCRIPTS}"
rm -rf "${WORK}/splat_gt_input" "${WORK}/manifests/splat_gt.txt"
"$PY" gt_colmap.py --manifest "${WORK}/manifests/hloc_test.txt" --out "${WORK}/splat_gt_input" \
  --radius-m "$RADIUS" --out-manifest "${WORK}/manifests/splat_gt.txt"
echo "End: $(date)"
