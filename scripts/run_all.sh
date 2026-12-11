#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build"
MODEL="${1:-$BUILD_DIR/model.onnx}"

[ -f "$MODEL" ] || { echo "model not found: $MODEL (用法: $0 <onnx路径>)" >&2; exit 1; }

echo "==== build ===="
cmake --build "$BUILD_DIR" -j"$(nproc)"

echo "==== ctest ===="
LLMDEPLOY_ONNX_MODEL="$MODEL" ctest --test-dir "$BUILD_DIR" --output-on-failure

echo "==== run ResNet50Classify ===="
exec "$BUILD_DIR/ResNet50Classify" "$MODEL" "$BUILD_DIR/fishOne.jpg"
