# Phase 3A-2 Profiling Hardening Notes

## Scope boundary

Phase 3A-2 does not add a new runtime feature.
It hardens the existing Phase 3A sync single-image benchmark by exposing stage-level timing through the current `SyncRunner::Run()` result path.

This step still measures a synchronous single-image loop over COCO val2017.
It does not represent video throughput, async throughput, or multithreaded pipeline performance.

## Public data extension

The public API shape stays stable except for a minimal approved data extension:

- `TimingProfile`
- `FrameResult::timing`

`SyncRunner::Run()` keeps the same signature.
No backend-specific details leak into public headers.

## Stage timing contract

Each `FrameResult` now carries:

- `preprocess_ms`
- `inference_ms`
- `postprocess_ms`
- `visualization_ms`
- `total_ms`

The stage definitions are:

- preprocess: image load, letterbox resize, tensor preparation
- inference: backend execution only
- postprocess: decode, thresholding, NMS, bbox remap
- visualization: result image write
- total: full `Run()` duration

## Benchmark contract

`ev_benchmark` now aggregates stage-level statistics for:

- preprocess
- inference
- postprocess
- visualization
- total

For each stage it records:

- mean
- p50
- p90
- p95
- p99
- min
- max

Correctness metrics remain separate from speed benchmarking.

## Why this matters

Phase 3A-2 adds technical depth because benchmark output can now explain where time is spent instead of reporting only an opaque end-to-end latency number.
That helps justify later pipeline-friendly or async-ready work without prematurely implementing queues, workers, or a video system in this phase.
