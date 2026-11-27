BENCH_DIR=${BENCH_DIR:?set BENCH_DIR to the benchmark folder of the DTE checkout}
[ -n "${BENCH_SITE:-}" ] && source "${BENCH_SITE}"
export DTE_DATA=${DTE_DATA:?set DTE_DATA to the curated dataset root}
export DTE_BENCH_WORK=${DTE_BENCH_WORK:-${DTE_DATA}/baselines}
export BENCH_DIR
SCRIPTS=${BENCH_DIR}/scripts
WORK=${DTE_BENCH_WORK}
CONDA_ROOT=${CONDA_ROOT:-$(conda info --base 2>/dev/null || true)}
YOLO_ENV=${YOLO_ENV:-yolo_bench}
HLOC_ENV=${HLOC_ENV:-hloc}
GS_ENV=${GS_ENV:-3dgs_cu124}
START_DELAY=${START_DELAY:-0}
export PYTHONUNBUFFERED=1

activate() {
  unset CONDA_SHLVL CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER 2>/dev/null || true
  source "${CONDA_ROOT:?set CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate "$1"
  if declare -F site_env >/dev/null; then site_env "$1"; fi
}

env_python() {
  echo "${CONDA_ROOT:?set CONDA_ROOT}/envs/$1/bin/python"
}

start() {
  sleep "${START_DELAY}"
  echo "Start: $(date)  Node: ${SLURMD_NODENAME:-$(hostname)}  Job: ${SLURM_JOB_ID:-none}"
  [ $# -gt 0 ] && md5sum "$@" || true
}
