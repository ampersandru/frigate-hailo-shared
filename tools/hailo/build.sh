#!/usr/bin/env bash
# Source preparation and optional SDK compilation, without touching Frigate.
set -euo pipefail
cd "$(dirname "$0")/../.."
export USER="${USER:-hailo-builder}"
ROOT="$PWD/.hailo-build"
WHEEL="$ROOT/vendor/hailo_dataflow_compiler-3.31.0-py3-none-linux_x86_64.whl"
case "${1:-help}" in
  setup)
    [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || {
      echo 'Use Linux x86-64 with Python 3.10 (see docs/building-hailo-models.md)'; exit 1;
    }
    [[ -f "$WHEEL" ]] || { echo "Download DFC 3.31.0 manually into: $WHEEL"; exit 1; }
    mkdir -p "$ROOT/output"
    python3.10 -m venv "$ROOT/converter"
    "$ROOT/converter/bin/python" -m pip install -r tools/hailo/converter-requirements.txt
    python3.10 -m venv "$ROOT/sdk"
    # DFC pins this historical wheel, absent from the ordinary PyPI index.
    "$ROOT/sdk/bin/python" -m pip install 'numpy<2' \
      'https://storage.googleapis.com/jax-releases/nocuda/jaxlib-0.4.13-cp310-cp310-manylinux2014_x86_64.whl'
    "$ROOT/sdk/bin/python" -m pip install "$WHEEL"
    "$ROOT/sdk/bin/python" -c 'from hailo_sdk_client import ClientRunner; print("DFC import passed")'
    "$ROOT/sdk/bin/python" -m pip freeze > "$ROOT/output/sdk-packages.txt"
    ;;
  prepare)
    "$ROOT/converter/bin/python" tools/hailo/build_models.py "${@:2}"
    ;;
  calibration)
    "$ROOT/converter/bin/python" tools/hailo/make_calibration.py "${@:2}"
    ;;
  compile)
    "$ROOT/sdk/bin/python" tools/hailo/compile_model.py "${@:2}"
    ;;
  *)
    echo 'Usage: bash tools/hailo/build.sh {setup|prepare --model bird|face|calibration ...|compile ...}'
    echo 'Read docs/building-hailo-models.md before compiling candidates.'
    ;;
esac
