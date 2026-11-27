#!/bin/bash
#SBATCH --job-name=bench_gslaunch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
set -euo pipefail
source "${BENCH_DIR:?}/config.sh"
M=${WORK}/manifests/splat_trainable_run1.txt
N=$(wc -l < "$M")
echo "trainable scenes: $N"
[ "$N" -gt 0 ] || exit 0
rm -rf "${WORK}/splat/3dgs"
G=$(MANIFEST=$M RUNS_ROOT=${WORK}/splat/3dgs sbatch --parsable ${GPU_ARGS:-} --array=0-$((N-1)) \
  --output="${WORK}/logs/3dgs_hloc.%A_%a.out" "${BENCH_DIR}/slurm/train_3dgs.sbatch")
K=$(MANIFEST=$M RUNS_ROOT=${WORK}/splat/3dgs OUT=${WORK}/results/3dgs_metrics.csv sbatch --parsable ${CPU_ARGS:-} \
  --dependency=afterany:$G --output="${WORK}/logs/3dgs_hloc_collect.%j.out" "${BENCH_DIR}/slurm/collect_3dgs.sbatch")
echo "3dgs array $G collect $K"
