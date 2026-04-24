# H1 TensorRT Hot-path Optimization

## Problem

The original TensorRT runtime wrapper allocated device buffers inside `TrtEngineRunner::Run()`.
That meant every frame could hit:

- `cudaMalloc`
- `cudaFree`

for both input and output buffers.

That behavior places GPU memory allocation directly on the inference hot path and distorts runtime cost, especially once TensorRT inference itself becomes very fast.

## Optimization

`TrtEngineRunner` now owns persistent device buffers:

- `input_buffer_`
- `output_buffer_`

`Run()` computes the required input and output byte sizes each call, then uses a capacity-based reuse policy:

- if existing capacity is large enough, reuse the buffer
- if a larger buffer is needed, reallocate once and keep the larger capacity

This keeps the runtime load-only and avoids per-frame `cudaMalloc` / `cudaFree` in the normal steady-state path.

## Scope boundary

This optimization does not change:

- public API
- `SyncRunner` signature
- ORT backend
- preprocess or postprocess behavior
- correctness flow
- benchmark contract

It only improves TensorRT device buffer lifetime management inside the backend wrapper.

## Future compatibility

The current project still targets the static 640 engine mainline.
Even so, the capacity-based buffer design is not hardcoded to 640.
It recomputes required byte sizes from the actual input and output tensor shapes each run.

That means future dynamic-shape or batching work can reuse the same capacity model without reintroducing per-frame allocation into the hot path.
