#!/usr/bin/env bash
# Prepared diagnostic workflow. Explicit paths replace server-specific defaults.
set -euo pipefail
if [[ $# -lt 7 || $# -gt 8 ]]; then
  printf 'Usage: bash %s MANIFEST ALIGNMENT_DIR CARLA_INPUT NEW_OUTPUT INSTANT_PYTHON CARLA_PYTHON CARLA_ROOT [PORT]\n' "$0" >&2
  exit 2
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
manifest="$1"
alignment="$2"
carla_input="$3"
preview="$4"
instant_python="$5"
carla_python="$6"
carla_root="$7"
port="${8:-27120}"
"$instant_python" "$script_dir/prepare_pinhole_preview.py" "$manifest" "$alignment" "$preview"
"$instant_python" "$script_dir/three_way_camera_plan.py" "$carla_input" "$alignment/alignment.json" "$preview/native_camera_plan.json"
"$carla_python" "$script_dir/diagnose_carla_map.py" "$carla_input" \
  --carla-root "$carla_root" --python "$carla_python" --port "$port" \
  --camera-plan "$preview/native_camera_plan.json" --output-dir "$preview/native_capture"
"$instant_python" "$script_dir/assemble_three_way_preview.py" "$preview"
printf 'Result directory: %s\n' "$preview"
