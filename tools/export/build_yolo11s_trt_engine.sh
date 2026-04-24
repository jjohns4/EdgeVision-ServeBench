#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DEFAULT_ONNX_PATH="${REPO_ROOT}/artifacts/models/yolo11s.onnx"
DEFAULT_ENGINE_PATH="${REPO_ROOT}/artifacts/engines/yolo11s_fp16.engine"

ONNX_PATH="${1:-${DEFAULT_ONNX_PATH}}"
ENGINE_PATH="${2:-${DEFAULT_ENGINE_PATH}}"

echo "TensorRT engine build helper"
echo "  onnx: ${ONNX_PATH}"
echo "  engine: ${ENGINE_PATH}"
echo "  precision: fp16"
echo "  input: static ONNX shape is used by default"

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
  --fp16

if [[ ! -s "${ENGINE_PATH}" ]]; then
  echo "error: TensorRT engine artifact was not generated: ${ENGINE_PATH}" >&2
  exit 1
fi

echo "Generated TensorRT engine artifact: ${ENGINE_PATH}"
