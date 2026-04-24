# Phase 2A Model Artifact Contract

## Scope boundary

Phase 2A only formalizes the project ONNX artifact source and output path.
It does not introduce TensorRT runtime integration, benchmarking, correctness reporting, or any C++ SDK runtime changes.

## Frozen source contract

- Model source: Ultralytics `YOLO11s`
- Exported runtime artifact for the current ORT baseline: `artifacts/models/yolo11s.onnx`
- Future TensorRT engine contract, reserved for a later phase only: `artifacts/engines/yolo11s_fp16.engine`

This step exists to replace ad-hoc manually exported ONNX files with a minimal reproducible project-local export entry point.

## Current runnable baseline

The current runnable baseline remains the Phase 1 ONNX Runtime single-image closed loop.
Phase 2A does not change the public API, does not change `SyncRunner`, and does not change the ORT inference path already used by `ev_detect_image`.

## Export entry point

Use the project export helper:

```bash
python3 tools/export/export_yolo11s_onnx.py
```

Default behavior:

- source weights: `yolo11s.pt`
- output path: `artifacts/models/yolo11s.onnx`
- export image size: `640`

The script also supports:

- `--output` to override the ONNX destination path
- `--imgsz` to override the export image size
- `--weights` to point at a specific Ultralytics YOLO11s checkpoint file if needed

The script prints the final ONNX file path after export completes.

## Environment expectation

The export flow is a Python-side helper only.
It is expected to run inside the project helper environment where the Ultralytics export dependency is available.
No Python dependency is added to the C++ SDK runtime, CMake, or public API surface.

## Path discipline

For project-internal demos and ORT validation, the canonical ONNX path is:

```text
artifacts/models/yolo11s.onnx
```

If demo YAML or local validation commands need an ONNX path, they should point to that canonical artifact unless there is a temporary local override for debugging.
