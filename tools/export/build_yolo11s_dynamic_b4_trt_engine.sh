#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DEFAULT_ONNX_PATH="${REPO_ROOT}/artifacts/models/yolo11s_dynamic.onnx"
DEFAULT_ENGINE_PATH="${REPO_ROOT}/artifacts/engines/yolo11s_dynamic_fp16_b4.engine"
DEFAULT_INPUT_NAME="images"
DEFAULT_MIN_SHAPE="1x3x640x640"
DEFAULT_OPT_SHAPE="2x3x640x640"
DEFAULT_MAX_SHAPE="4x3x640x640"

ONNX_PATH="${1:-${DEFAULT_ONNX_PATH}}"
ENGINE_PATH="${2:-${DEFAULT_ENGINE_PATH}}"
INPUT_NAME="${TRT_INPUT_NAME:-${DEFAULT_INPUT_NAME}}"
MIN_SHAPE="${TRT_MIN_SHAPE:-${DEFAULT_MIN_SHAPE}}"
OPT_SHAPE="${TRT_OPT_SHAPE:-${DEFAULT_OPT_SHAPE}}"
MAX_SHAPE="${TRT_MAX_SHAPE:-${DEFAULT_MAX_SHAPE}}"

echo "TensorRT batch-capable engine build helper"
echo "  mode: batch proof profile"
echo "  onnx: ${ONNX_PATH}"
echo "  engine: ${ENGINE_PATH}"
echo "  precision: fp16"
echo "  input_name: ${INPUT_NAME}"
echo "  profile: min=${MIN_SHAPE} opt=${OPT_SHAPE} max=${MAX_SHAPE}"
echo "  note: profile explicitly enables batch=1/2/4 with [N,3,H,W] input shapes"

if ! command -v trtexec >/dev/null 2>&1; then
  echo "error: trtexec was not found in PATH." >&2
  exit 1
fi

if [[ ! -f "${ONNX_PATH}" ]]; then
  echo "error: ONNX artifact does not exist: ${ONNX_PATH}" >&2
  exit 1
fi

ENGINE_DIR="$(dirname "${ENGINE_PATH}")"
mkdir -p "${ENGINE_DIR}"

trtexec \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${ENGINE_PATH}" \
  --fp16 \
  --minShapes="${INPUT_NAME}:${MIN_SHAPE}" \
  --optShapes="${INPUT_NAME}:${OPT_SHAPE}" \
  --maxShapes="${INPUT_NAME}:${MAX_SHAPE}"

if [[ ! -s "${ENGINE_PATH}" ]]; then
  echo "error: batch TensorRT engine artifact was not generated: ${ENGINE_PATH}" >&2
  exit 1
fi

echo "Generated batch-capable TensorRT engine artifact: ${ENGINE_PATH}"
