# Phase 2B TensorRT Load-Only Notes

## Scope boundary

Phase 2B adds a TensorRT load-only single-image inference path.
It does not add engine building, build-if-missing behavior, benchmark logic, correctness reports, or async execution.

## Runtime contract

- `backend=onnxruntime` keeps the existing ONNX Runtime single-image baseline.
- `backend=tensorrt` requires a prebuilt engine artifact at `model.engine_path`.
- If the engine artifact is missing, initialization must fail with an explicit missing-artifact error.

## Artifact contract

- Canonical ONNX path: `artifacts/models/yolo11s.onnx`
- Canonical TensorRT engine path for the current V1 contract: `artifacts/engines/yolo11s_fp16.engine`

Phase 2B consumes the TensorRT engine artifact only.
It does not define or implement the engine build pipeline itself.

## Shared pipeline boundary

TensorRT reuses the same preprocess, postprocess, and result visualization path already used by the ONNX Runtime baseline.
That keeps geometry handling and output rendering aligned while backend execution remains an internal implementation detail.
