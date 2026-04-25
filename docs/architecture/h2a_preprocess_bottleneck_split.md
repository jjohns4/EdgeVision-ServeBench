# H2-A Preprocess Bottleneck Split

## Scope boundary

H2-A is a profiling and bottleneck-isolation step.
Its job is to break the current `preprocess_ms` number into smaller pieces so the benchmark can show whether the dominant cost is image loading / decode or the actual resize, normalization, and tensor packing work.

This is not async pipeline work, not batching, not CUDA preprocess, and not a TensorRT backend change.

## Timing contract

The benchmark now reports these preprocess sub-stages:

- `image_load_ms`
- `resize_letterbox_ms`
- `normalize_chw_ms`
- `tensor_pack_ms`

`preprocess_ms` remains the overall preprocess total.
The new fields only explain where the time went.

## Preload benchmark

`benchmark.preload_images: true` makes `ev_benchmark` load the selected COCO images once at startup and register them in an internal cache.
The per-frame benchmark loop still uses the existing `SyncRunner` path, but preprocess can now reuse the cached image and report `image_load_ms` close to zero.

That separation makes it easier to tell whether the bottleneck is:

- disk I/O and decode
- or pure image transform and tensor preparation

The preload time is printed separately and is excluded from per-frame latency summary statistics.

## Interpretation

If `image_load_ms` drops near zero when preload is enabled, the benchmark is confirming that load/decode was a meaningful part of the original preprocess cost.
If `resize_letterbox_ms`, `normalize_chw_ms`, or `tensor_pack_ms` stay high, then the bottleneck is in actual image preparation rather than I/O.

## Phase boundary

This step is for measurement and diagnosis only.
It does not imply a CUDA preprocess rewrite, a dynamic-shape design, a batch design, or an async pipeline design.
Those decisions should be based on the measured breakdown, not assumed in advance.
