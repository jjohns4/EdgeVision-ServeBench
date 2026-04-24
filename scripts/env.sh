#!/usr/bin/env bash

export EDGEVISION_ROOT="$HOME/workspace/EdgeVision-SDK"

export TENSORRT_ROOT="$HOME/opt/TensorRT-10.11.0.33"
export ONNXRUNTIME_ROOT="$HOME/opt/onnxruntime"

export TENSORRT_LIB_DIR="$TENSORRT_ROOT/targets/x86_64-linux-gnu/lib"
export ONNXRUNTIME_LIB_DIR="$ONNXRUNTIME_ROOT/lib"

export LD_LIBRARY_PATH="$TENSORRT_LIB_DIR:$ONNXRUNTIME_LIB_DIR:${LD_LIBRARY_PATH}"
