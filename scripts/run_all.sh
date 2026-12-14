#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build"
RESNET_MODEL="${1:-$BUILD_DIR/model.onnx}"
YOLO_MODEL="${2:-$BUILD_DIR/yolov8n.onnx}"

if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
  echo "==== configure ===="
  cmake -B "$BUILD_DIR" -S "$ROOT"
fi

echo "==== build ===="
cmake --build "$BUILD_DIR" -j"$(nproc)"

echo "==== ctest ===="
CTEST_ENV=()
if [ -f "$RESNET_MODEL" ]; then
  CTEST_ENV+=("CVMODELDEPLOY_ONNX_MODEL=$RESNET_MODEL")
fi
if [ -f "$YOLO_MODEL" ]; then
  CTEST_ENV+=("CVMODELDEPLOY_YOLO_ONNX=$YOLO_MODEL")
fi
env "${CTEST_ENV[@]}" ctest --test-dir "$BUILD_DIR" --output-on-failure

if [ -f "$RESNET_MODEL" ]; then
  echo "==== run ResNet50Classify ===="
  "$BUILD_DIR/ResNet50Classify" "$RESNET_MODEL" "$BUILD_DIR/fishOne.jpg"
else
  echo "skip ResNet50Classify: model not found ($RESNET_MODEL)"
fi

if [ -f "$YOLO_MODEL" ]; then
  echo "==== run YoloV8Detect ===="
  "$BUILD_DIR/YoloV8Detect" "$YOLO_MODEL" "$BUILD_DIR/bus.jpg"
else
  echo "skip YoloV8Detect: model not found ($YOLO_MODEL)"
fi
