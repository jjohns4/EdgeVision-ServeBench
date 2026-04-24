# EdgeVision-SDK

A C++17 + CMake vision inference SDK built around TensorRT and ONNX Runtime C++ API.

## Current Status
- Step 0: environment / repo / data / agent preparation

## Frozen V1 Scope
- Model: YOLO11s
- Primary backend: TensorRT
- Comparison backend: ONNX Runtime
- Official validation dataset: COCO val2017

COCO val2017 correctness:

ONNX Runtime:
AP@[0.50:0.95] = 0.4058
AP@0.50        = 0.5382
AP@0.75        = 0.4397
AR@100         = 0.4622

TensorRT FP16:
AP@[0.50:0.95] = 0.4059
AP@0.50        = 0.5384
AP@0.75        = 0.4398
AR@100         = 0.4623

Consistency:
ORT detections = 29737
TRT detections = 29752
mean detection count diff / image = 0.026129
top1 score diff mean = 0.000622
top1 category match ratio = 0.997367