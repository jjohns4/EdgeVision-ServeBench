# H5-A AsyncRunner Minimal Real Pipeline

## Scope boundary

H5-A introduces a real asynchronous image-sequence pipeline in the C++ SDK.
It is not a wrapper that calls `SyncRunner::Run()` from multiple threads.

This phase only targets:

- TensorRT backend
- batch size 1
- image-sequence input
- bounded blocking queue
- one preprocess worker
- one infer/postprocess worker
- async throughput summary

It does not add video, streaming, INT8, batching, async inference fan-out, or Jetson/Orin-specific work.

## Pipeline shape

The pipeline is intentionally stage-based:

- source
- preprocess
- infer/postprocess
- sink

The source thread submits image paths in order.
The preprocess worker loads and prepares inputs.
The infer/postprocess worker owns the TensorRT execution path and converts outputs to detections.
The sink runs on the caller thread and consolidates throughput and timing summary data.

## Bounded queue behavior

Each handoff between stages uses a bounded blocking queue.
That keeps memory use controlled and preserves backpressure between stages.

This is the important difference from a simple multi-threaded loop:

- stage work is separated
- handoff is explicit
- backpressure exists
- the TensorRT context is only used in the infer/postprocess worker

## Measurement boundary

H5-A is about throughput and pipeline behavior.
It is not a single-image latency tuning step.

The resulting summary reports wall time, throughput FPS, and stage mean timings so the pipeline effect can be evaluated without conflating it with correctness evaluation.

## Phase boundary

Batching remains out of scope for H5-A.
H5-B can later compare synchronous and asynchronous pipelines, but this phase only establishes the minimal real pipeline needed for that comparison.
