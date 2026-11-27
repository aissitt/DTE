#!/bin/bash
#SBATCH --job-name=dte_smoke
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

LOG_DIR="${DTE_LOG_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/SLURM/logs}"
mkdir -p "$LOG_DIR"

set -uo pipefail


BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROJECT_ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLEND_FILE="${PROJECT_ROOT}/Scene/programmatic_setup.blend"
OUT="${DTE_SMOKE_OUT:-${LOG_DIR}/smoke_${SLURM_JOB_ID:-local}}"

rm -rf "${OUT}"
mkdir -p "${OUT}/inspection" "${OUT}/ephemeris"

echo "====== DTE smoke ======"
echo "Node:   ${SLURMD_NODENAME:-$(hostname)}"
echo "Repo:   ${PROJECT_ROOT}"
echo "Commit: $(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Out:    ${OUT}"
echo "======================="

status=0

echo
echo "===== inspection: two frames with the shipped config ====="
"${BLENDER}" -b "${BLEND_FILE}" --python-exit-code 1 -P "${PROJECT_ROOT}/Scene/run.py" -- \
    --project_root "${PROJECT_ROOT}" \
    --output_path "${OUT}/inspection" \
    --frame_chunk_start 0 --frame_chunk_end 2 \
    --save_frames --export_chaser_transforms --export_object_transforms \
    --export_transforms_frames camera,world,lvlh,body --run || status=1

cat > "${OUT}/ephemeris/mission.csv" <<'CSV'
EphemerisDate,Target_X,Target_Y,Target_Z,Target_Vx,Target_Vy,Target_Vz,Target_qw,Target_qx,Target_qy,Target_qz,Chaser_X,Chaser_Y,Chaser_Z,Chaser_qw,Chaser_qx,Chaser_qy,Chaser_qz,Moon_X,Moon_Y,Moon_Z,Sun_X,Sun_Y,Sun_Z,Lighting
2026-06-16 13:18:47.000,5000.000000,-1150.000000,4466.000000,-4.898193,1.126584,5.773967,0.385605,0.514173,0.751205,-0.150418,3370.000000,489.000000,5977.000000,0.708020,0.540278,0.041394,-0.452873,-95862.000000,308201.000000,158547.000000,13101450.000000,138912867.000000,60216421.000000,1
2026-06-16 13:18:48.000,4995.101807,-1148.873416,4471.773967,-4.904526,1.128041,5.768311,0.385605,0.514173,0.751205,-0.150418,3365.591626,490.013926,5982.196571,0.708020,0.540278,0.041394,-0.452873,-95862.000000,308201.000000,158547.000000,13101450.000000,138912867.000000,60216421.000000,1
CSV

cat > "${OUT}/ephemeris/config.json" <<CFG
{
  "ephemeris_csv": "${OUT}/ephemeris/mission.csv",
  "camera_preset": "HyperScape100",
  "enable_stars": false,
  "streak": {"enabled": false},
  "sensor_noise": false,
  "frame_step": 1,
  "framerate": 1.0
}
CFG

echo
echo "===== ephemeris: two frames from a generated mission CSV ====="
"${BLENDER}" -b "${BLEND_FILE}" --python-exit-code 1 -P "${PROJECT_ROOT}/Scene/run.py" -- \
    --project_root "${PROJECT_ROOT}" --config "${OUT}/ephemeris/config.json" \
    --inspection_orbit EPHEMERIS_CSV --RSO_name Jason-1 \
    --output_path "${OUT}/ephemeris/out" --save_frames --run || status=1

echo
echo "===== outputs ====="
find "${OUT}" -maxdepth 3 -name "*.json" | sort
echo "frames:"
find "${OUT}" -name "*.png" | wc -l

echo
if [ "${status}" -eq 0 ]; then
    echo "SMOKE PASSED"
else
    echo "SMOKE FAILED"
fi
exit "${status}"
