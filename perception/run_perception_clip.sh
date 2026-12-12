#!/usr/bin/env bash
# Portable wrapper; no dataset download, authentication, or model rendering.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
  printf 'Usage: bash %s MANIFEST RENDERED_MP4 NEW_OUTPUT_ROOT [PYTHON]\n' "$0" >&2
  exit 2
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
manifest="$1"
video="$2"
result="$3"
python="${4:-python}"
if [[ -e "$result" ]]; then
  printf 'Output already exists: %s\n' "$result" >&2
  exit 2
fi
"$python" "$script_dir/compare_nurec_detection.py" "$manifest" "$video" "$result/detection_pilot"
"$python" "$script_dir/analyze_nurec_pilot.py" "$result/detection_pilot" "$result/detection_analysis"
printf 'Results: %s\n' "$result"
