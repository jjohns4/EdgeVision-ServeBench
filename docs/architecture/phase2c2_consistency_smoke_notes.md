# Phase 2C2 Consistency Smoke Notes

## Scope boundary

Phase 2C2 generalizes the COCO prediction exporter so the same app can export either ONNX Runtime or TensorRT detections based on `runtime.backend`.
It also adds a small consistency smoke check between ORT and TRT prediction JSON files.

This step does not add benchmark logic, profiling, async execution, or video flow.

## Exporter contract

- Primary exporter target: `ev_export_coco`
- Compatibility target: `ev_export_coco_ort`
- Backend selection is driven by YAML `runtime.backend`
- `onnxruntime` uses the existing ORT runtime path through `SyncRunner`
- `tensorrt` uses the existing TensorRT load-only runtime path through `SyncRunner`

The exporter remains a sidecar app. It does not move correctness logic into the SDK library.

## Artifacts

- ORT smoke prediction JSON:
  `artifacts/outputs/coco_ort/instances_val2017_predictions.json`
- ORT full prediction JSON:
  `artifacts/outputs/coco_ort_full/instances_val2017_predictions.json`
- TRT smoke prediction JSON:
  `artifacts/outputs/coco_trt/instances_val2017_predictions.json`
- TRT full prediction JSON:
  `artifacts/outputs/coco_trt_full/instances_val2017_predictions.json`

TensorRT engine generation is still out of scope here.
Phase 2C2 only consumes a prebuilt engine artifact such as `artifacts/engines/yolo11s_fp16.engine`.

## Smoke check contract

`tools/eval/compare_coco_predictions.py` is a lightweight consistency smoke check.
It compares exported ORT and TRT prediction JSON files and reports:

- common image count
- ORT total detections
- TRT total detections
- per-image detection count absolute difference mean and max
- top-1 score absolute difference mean and max
- top-1 bbox L1 difference mean and max
- top-1 category match ratio

This is not a full correctness or benchmarking system.
It is only a small sanity check to catch obvious divergence before later benchmark and profiling work.
