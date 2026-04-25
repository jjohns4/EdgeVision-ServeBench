# H2-B1 CPU Tensor Pack Optimization

## Scope boundary

H2-A already showed that the dominant preprocess cost on the TensorRT path was not image loading or resize.
The remaining hot spot was tensor packing.

H2-B1 is a CPU-side hot-path optimization only.
It does not change backend runtime behavior, public API, correctness flow, batching, dynamic shape, or async execution.

## Optimization

The preprocess pack step now:

- reads directly from the `letterboxed` `CV_8UC3` image
- fuses BGR to RGB conversion
- fuses `/255.0` normalization
- writes directly into CHW float32 tensor storage

This removes the extra `rgb_image` and `float_image` intermediate `Mat` objects and avoids `cv::Mat::at<>` in the hot loop.

## Timing interpretation

`tensor_pack_ms` now represents the fused CPU loop.
`normalize_chw_ms` is kept as a compatibility field and is effectively zero in this implementation.

## Phase boundary

This step is still CPU-only preprocessing.
If tensor packing remains expensive after this fusion, the next decisions should be based on the measured profile:

- host tensor buffer reuse if allocation or resizing is still significant
- CUDA preprocess if CPU transform cost remains the bottleneck

This step does not pre-commit to either path.
