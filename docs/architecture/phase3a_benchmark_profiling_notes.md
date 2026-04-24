# Phase 3A Benchmark Profiling Notes

## Scope boundary

Phase 3A only adds a synchronous single-image benchmark loop on COCO val2017.
It uses the existing `SyncRunner` and compares ONNX Runtime against TensorRT FP16 in the current load-only runtime design.

This step does not change correctness flow, does not add COCOeval, does not add video benchmarking, and does not add async or multithreaded execution.

## Benchmark contract

- Dataset: COCO val2017 image directory
- Input size: 640x640
- Batch size: 1
- Execution model: synchronous single-image loop
- Smoke benchmark default: `eval.max_images = 50`

The benchmark app records end-to-end latency around `SyncRunner::Run()`.
Phase 3A-2 additionally hardens this path with stage-level timing carried through `FrameResult::timing`.

## Outputs

- ORT smoke summary:
  `artifacts/logs/benchmark/ort_benchmark_summary.json`
- TRT smoke summary:
  `artifacts/logs/benchmark/trt_benchmark_summary.json`
- Comparison markdown:
  `artifacts/logs/benchmark/benchmark_comparison.md`

Each summary JSON contains:

- `backend`
- `model_name`
- `image_count`
- `total_detections`
- `total_time_ms`
- `mean_latency_ms`
- `p50_latency_ms`
- `p90_latency_ms`
- `p95_latency_ms`
- `fps`

It also contains a `latency_ms` object with stage-level profiling for:

- `preprocess`
- `inference`
- `postprocess`
- `visualization`
- `total`

## Visualization side effect boundary

The current sync runtime still produces a visualization file as part of its internal path.
Phase 3A does not modify that runtime path.
Instead, the benchmark configs point visualization to a fixed sink file, and the benchmark app removes that sink file after the run so benchmark artifacts stay focused on summaries instead of per-image outputs.

## Phase boundary

Benchmarking remains separate from correctness.
TensorRT engine generation is still out of scope; runtime only consumes a prebuilt engine artifact.
Phase 3B is where video demo work begins.
