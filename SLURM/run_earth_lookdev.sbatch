#!/bin/bash
#SBATCH --job-name=dte_lookdev
#SBATCH --output=SLURM/logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00

set -uo pipefail
ROOT="${DTE_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
BLENDER="${BLENDER:-$(command -v blender || echo "$HOME/blender/blender")}"
export LD_LIBRARY_PATH="$(dirname "$BLENDER")/lib_x11${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
BPY="${DTE_BLENDER_PYTHON:-$(dirname "$BLENDER")/4.3/python/bin/python3.11}"
TAG="${TAG:?set TAG}"
OUT="${OUT_ROOT:-${ROOT}/output_runs/lookdev}/${TAG}"
PARAMS="${PARAMS:-}"
[ -z "$PARAMS" ] && PARAMS="{}"
VIEWS="${VIEWS:-epic,far,leo}"
CLOUD_ARGS=()
if [ -n "${CLOUD_DIR:-}" ]; then CLOUD_ARGS=(--cloud_dir "${CLOUD_DIR}"); fi

sleep "${SETTLE:-120}"
md5sum "$ROOT"/Shaders/earth_*.osl "$ROOT"/Scene/shaders.py "$ROOT"/Scene/import_objects.py "$ROOT"/Validation/render_earth_lookdev.py
rm -rf "$OUT"; mkdir -p "$OUT"
echo "tag $TAG params $PARAMS views $VIEWS"
"$BLENDER" -b "$ROOT/Scene/programmatic_setup.blend" --python-exit-code 1 -P "$ROOT/Validation/render_earth_lookdev.py" -- \
    --project_root "$ROOT" --output_dir "$OUT" --params "$PARAMS" --views "$VIEWS" --resolution "${RES:-768}" "${CLOUD_ARGS[@]}"
echo "blender rc $?"
if [ -d "$OUT/epic" ] && ls "$OUT"/epic/*.png >/dev/null 2>&1; then
    "$BPY" "$ROOT/Validation/compare_metrics.py" --reference "$ROOT/Validation/epic_cache/${EPIC_REF:-natural}" \
        --synthetic "$OUT/epic" --metadata "$ROOT/Validation/epic_cache/metadata.json" \
        --output "$OUT/metrics.json" 2>&1 | tail -3
fi
"$BPY" "$ROOT/Validation/lookdev_sheet.py" "$OUT" "$ROOT/Validation/epic_cache/${EPIC_REF:-natural}"
