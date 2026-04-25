# H5-C Async Pipeline Stability & Contract Hardening

## Scope boundary

H5-A established a real async pipeline:

- source
- preprocess
- TensorRT infer/postprocess
- sink

H5-B froze the sync versus async throughput comparison.
H5-C does not add new pipeline capability.
It hardens the async path so the contract is stable enough to carry as a project highlight.

## Stability contract

The async pipeline remains one preprocess worker and one infer worker.
The TensorRT context stays confined to the infer worker.
The bounded queue stays in place to prevent unbounded memory growth.

This phase focuses on:

- thread join discipline
- queue close behavior
- error propagation
- summary schema validation

## Throughput boundary

Async throughput improves multi-frame throughput.
It does not guarantee lower per-frame latency.

That distinction matters because the async pipeline is a pipeline-shape improvement, not a single-frame latency rewrite.

## Future extension boundary

Batching is still out of scope here.
If later work adds more workers or batching, the TensorRT context model and result ordering behavior must be re-evaluated explicitly rather than assumed safe.

## Phase boundary

H5-C closes the engineering contract around the existing async pipeline.
It does not replace H5-A, H5-B, or the earlier SyncRunner and TensorRT mainline.
