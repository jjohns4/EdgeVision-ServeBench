# H5-B Sync vs Async Throughput Comparison

## Scope boundary

H5-A introduced a real asynchronous image-sequence pipeline.
H5-B does not change that pipeline.
It only consolidates the sync versus async comparison into reproducible configs, a comparison script, and documentation.

## Comparison contract

The fixed H5 comparison setup uses:

- TensorRT FP16 static engine
- input size 640x640
- queue capacity 8
- preprocess workers = 1
- infer workers = 1
- batch size = 1

This phase does not add batching, async fan-out, queue sweeps, video demo work, or Jetson/Orin-specific changes.

## What the comparison means

Async throughput improves multi-frame throughput; it does not necessarily reduce per-frame stage latency.

That is why the comparison captures both:

- overall throughput and wall time
- stage mean timings for preprocess, inference, and postprocess

The comparison is intended to show the throughput benefit of the pipeline boundary, not to claim a universal latency reduction.

## Smoke and stability runs

The 50-image configs are useful for smoke validation.
The 500-image configs provide a more stable comparison for reporting.

The generated Markdown report should be produced directly from benchmark summary JSON files.
No hardcoded local results belong in this document.

## Phase boundary

H5-B only freezes comparison and reporting.
H5-A remains the real pipeline implementation.
`SyncRunner` remains the single-image baseline, and H1/H2/H3 remain unchanged.
