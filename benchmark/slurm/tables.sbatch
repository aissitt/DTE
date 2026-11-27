#!/bin/bash
#SBATCH --job-name=bench_tables
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:40:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
PY=$(env_python "$YOLO_ENV")
R=${WORK}/results
start "${SCRIPTS}/retention.py" "${SCRIPTS}/seed_table.py" "${SCRIPTS}/peek_summary.py" "${SCRIPTS}/collect_3dgs.py" "${SCRIPTS}/tables.py"
cd "${SCRIPTS}"
SEEDS=${SEEDS:-7 8 9}
for s in ${SEEDS}; do
  E=()
  for t in det seg; do
    f=${R}/yolo/physical_${t}_s${s}.csv
    [ -f "$f" ] && E+=("$f")
  done
  if [ "${#E[@]}" -gt 0 ]; then
    rm -f "${R}/retention_s${s}.csv"
    "$PY" retention.py --evals "${E[@]}" --out "${R}/retention_s${s}.csv"
  fi
done
rm -f "${R}/yolo_seed_table.csv" "${R}/retention_seed_table.csv"
"$PY" seed_table.py --out "${R}/yolo_seed_table.csv" --out-retention "${R}/retention_seed_table.csv"
if ls "${R}"/peek/*.csv >/dev/null 2>&1; then
  rm -f "${R}/peek_stability.csv" "${R}/peek_rvc_profiles.csv"
  "$PY" peek_summary.py --out "${R}/peek_stability.csv" --profiles "${R}/peek_rvc_profiles.csv"
fi
"$PY" tables.py | tee "${R}/tables.txt"
echo "End: $(date)"
