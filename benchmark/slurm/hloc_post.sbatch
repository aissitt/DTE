#!/bin/bash
#SBATCH --job-name=bench_hpost
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
PY=$(env_python "$HLOC_ENV")
MANIFEST=${MANIFEST:-${WORK}/manifests/hloc_test.txt}
RUN=${RUN:-1}
HLOC_ROOT=${HLOC_ROOT:-${WORK}/hloc/run${RUN}}
OUT=${OUT:-${WORK}/results/hloc_metrics_run${RUN}.csv}
SPLAT_MANIFEST=${SPLAT_MANIFEST:-${WORK}/manifests/splat_trainable_run${RUN}.txt}
start "${SCRIPTS}/hloc_eval.py" "${SCRIPTS}/prep_for_splatting.py" "${SCRIPTS}/split_colmap.py" "$MANIFEST"
mkdir -p "$(dirname "$OUT")"
cd "${SCRIPTS}"
rm -f "$OUT" "$SPLAT_MANIFEST"
"$PY" hloc_eval.py --manifest "$MANIFEST" --hloc-root "$HLOC_ROOT" --out "$OUT"
"$PY" prep_for_splatting.py --manifest "$MANIFEST" --hloc-root "$HLOC_ROOT" \
  --out-manifest "$SPLAT_MANIFEST" --min-registered "${MIN_REG:-50}"
echo "End: $(date)"
