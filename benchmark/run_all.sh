#!/bin/bash
set -euo pipefail
export BENCH_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${BENCH_DIR}/config.sh"
RADIUS=${RADIUS:?set RADIUS to the test RSO bounding radius in m}
SEEDS=${SEEDS:-7 8 9}
HLOC_RUNS=${HLOC_RUNS:-5}
GS_REPS=${GS_REPS:-3}
export GPU_ARGS="${GPU_PARTITION:+--partition=${GPU_PARTITION}} ${SBATCH_GPU_EXTRA:-}"
export CPU_ARGS="${CPU_PARTITION:+--partition=${CPU_PARTITION}} ${SBATCH_CPU_EXTRA:-}"
S=${BENCH_DIR}/slurm
L=${WORK}/logs
read -r SEED_A SEED_B _ <<< "${SEEDS}"
NTEST=$(cat "${BENCH_DIR}"/split/physical_test.txt "${BENCH_DIR}"/split/heuristic_test.txt | grep -c .)
ANY=()

if [ "${CLEAN:-0}" = "1" ]; then
  rm -rf "${WORK}"/{yolo,yolo_runs,results,hloc,hloc_stage,splat,splat_gt_input,manifests}
fi
for d in yolo_runs results hloc splat splat_gt_input; do
  if [ -e "${WORK}/$d" ]; then
    echo "${WORK}/$d exists; move it aside or rerun with CLEAN=1" >&2
    exit 1
  fi
done
mkdir -p "$L" "${WORK}/results/peek" "${WORK}/manifests"

gpu() { local n=$1; shift; sbatch --parsable ${GPU_ARGS} --output="$L/$n.%j.out" "$@"; }
cpu() { local n=$1; shift; sbatch --parsable ${CPU_ARGS} --output="$L/$n.%j.out" "$@"; }
gpu_array() { local n=$1; shift; sbatch --parsable ${GPU_ARGS} --output="$L/$n.%A_%a.out" "$@"; }

B=$(cpu build_data "$S/build_data.sbatch")
echo "build_data $B"

declare -A TR EV
for s in ${SEEDS}; do for r in physical heuristic; do for t in det seg; do
  k=${r}_${t}_s${s}
  TR[$k]=$(REGIME=$r TASK=$t SEED=$s gpu "train_$k" --dependency=afterok:$B "$S/yolo_train.sbatch")
  EV[$k]=$(REGIME=$r TASK=$t SEED=$s gpu "eval_$k" --dependency=afterok:${TR[$k]} "$S/eval_yolo.sbatch")
  echo "$k train ${TR[$k]} eval ${EV[$k]}"
done; done; done

for run in $(seq 1 "${HLOC_RUNS}"); do
  H=$(OUTPUTS_ROOT=${WORK}/hloc/run$run STAGE_ROOT=${WORK}/hloc_stage/run$run \
    gpu_array "hloc_run$run" --dependency=afterok:$B --array=0-$((NTEST-1)) "$S/hloc.sbatch")
  P=$(RUN=$run cpu "hloc_post_run$run" --dependency=afterany:$H "$S/hloc_post.sbatch")
  ANY+=($P)
  echo "hloc run $run: array $H post $P"
  if [ "$run" = 1 ]; then
    G=$(cpu launch_3dgs_hloc --dependency=afterok:$P "$S/launch_3dgs_hloc.sbatch")
    echo "3dgs from hloc run 1: launcher $G"
  fi
done

C=$(RADIUS=$RADIUS cpu gt_colmap --dependency=afterok:$B "$S/gt_colmap.sbatch")
echo "gt_colmap $C"
for rep in $(seq 1 "${GS_REPS}"); do
  A=$(MANIFEST=${WORK}/manifests/splat_gt.txt RUNS_ROOT=${WORK}/splat/3dgs_gt_rep$rep \
    gpu_array "3dgs_gt_rep$rep" --dependency=afterok:$C --array=0-$((NTEST-1)) "$S/train_3dgs.sbatch")
  K=$(MANIFEST=${WORK}/manifests/splat_gt.txt RUNS_ROOT=${WORK}/splat/3dgs_gt_rep$rep \
    OUT=${WORK}/results/3dgs_gt_metrics_rep$rep.csv cpu "3dgs_gt_collect_rep$rep" --dependency=afterany:$A "$S/collect_3dgs.sbatch")
  ANY+=($K)
  echo "3dgs gt rep $rep: array $A collect $K"
done

PK=()
for r in physical heuristic; do for t in det seg; do
  for s in ${SEEDS}; do
    modes="phase regime"
    [ "$s" = "${SEED_A}" ] && modes="regime phase distance"
    for m in $modes; do
      PK+=($(NAME=${r}_${t}_s${s} MODE=$m gpu "peek_${r}_${t}_s${s}_$m" --dependency=afterok:${TR[${r}_${t}_s${s}]}:$B "$S/peek_stability.sbatch"))
    done
  done
  if [ -n "${SEED_B:-}" ]; then
    PK+=($(NAME=${r}_${t}_s${SEED_A} MODE=seed WEIGHTS_B=${WORK}/yolo_runs/${r}_${t}_s${SEED_B}/weights/best.pt \
      OUT=${WORK}/results/peek/${r}_${t}_s${SEED_A}_vs_s${SEED_B}_seed.csv \
      gpu "peek_${r}_${t}_seed" --dependency=afterok:${TR[${r}_${t}_s${SEED_A}]}:${TR[${r}_${t}_s${SEED_B}]} "$S/peek_stability.sbatch"))
  fi
done; done
echo "peek ${#PK[@]} jobs"

DEPS=$(IFS=:; echo "afterok:${EV[*]}:${PK[*]},afterany:${ANY[*]}")
T=$(SEEDS="${SEEDS}" cpu tables --dependency=$DEPS "$S/tables.sbatch")
echo "tables $T writes ${WORK}/results/tables.txt; the 3DGS-from-HLoc runs are submitted by launch_3dgs_hloc, so rerun slurm/tables.sbatch after they finish"
