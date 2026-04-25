# H3-A Dynamic Shape Artifacts

## Scope boundary

H3-A only prepares dynamic ONNX and dynamic TensorRT engine artifacts.
It does not change runtime behavior, does not touch `SyncRunner`, and does not enable dynamic inference yet.

Static ONNX and static TensorRT engine artifacts remain the current stable baseline and stay unchanged.

## Dynamic ONNX artifact

The YOLO11s exporter now supports a dynamic export mode that writes a separate artifact:

- `artifacts/models/yolo11s_dynamic.onnx`

This keeps the static artifact path intact:

- `artifacts/models/yolo11s.onnx`

The dynamic export is still based on the same YOLO11s model, `imgsz=640`, and `simplify=True`.

## Dynamic TensorRT engine artifact

The dynamic TensorRT engine is also an offline artifact:

- `artifacts/engines/yolo11s_dynamic_fp16.engine`

Because the ONNX input is dynamic, TensorRT needs a single optimization profile.
The default profile for H3-A is:

- min: `1x3x320x320`
- opt: `1x3x640x640`
- max: `1x3x1280x1280`

The runtime remains load-only.
This phase only formalizes how to generate the artifact, not how to execute it dynamically.

## Why not batching, async, or INT8 here

Batching and async are runtime design topics, not artifact preparation topics.
INT8 adds calibration and accuracy policy complexity that is unrelated to establishing a clean dynamic-shape artifact contract.

H3-A stays focused on reproducible artifact generation so H3-B can introduce runtime dynamic-shape support on top of a known-good contract.

## Phase boundary

H3-B is the step that will connect these dynamic artifacts to runtime support.
Until then, the current static runtime / correctness / benchmark path remains the source of truth.
