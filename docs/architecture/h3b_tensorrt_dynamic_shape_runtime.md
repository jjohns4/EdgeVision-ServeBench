# H3-B TensorRT Dynamic Shape Runtime

## Scope boundary

H3-A only prepared dynamic artifacts:

- `artifacts/models/yolo11s_dynamic.onnx`
- `artifacts/engines/yolo11s_dynamic_fp16.engine`

H3-B is the runtime step that makes the existing TensorRT backend load and execute that dynamic engine.
This phase does not add batching, async execution, or INT8.

## Runtime contract

The TensorRT runtime remains load-only.
It still consumes a prebuilt engine from `model.engine_path` and does not build engines at runtime.

For dynamic engines, the runtime now:

- accepts batch=1 NCHW input shapes
- calls `setInputShape()` before enqueue when the engine input has dynamic dimensions
- re-reads output tensor shape after input shape is set
- sizes the output buffer from the resolved output shape

Static engines remain the baseline and continue to work unchanged.

## Shape contract

The supported input shape in this phase is:

- `{1, 3, H, W}`

The model configuration decides the requested height and width.
This phase does not hardcode `640`.

The output shape is intentionally not assumed to be static.
It must be retrieved after `setInputShape()` so the runtime can support dynamic candidate counts and shape-dependent outputs.

## Benchmark and correctness boundary

This step does not change preprocessing, ORT behavior, or correctness logic.
Static benchmark and COCO correctness flows remain the mainline reference.

The new dynamic demo and benchmark configs only validate that the runtime can execute the dynamic TensorRT engine for:

- 320
- 640
- 1280

## Phase boundary

H3-B is runtime support only.
H3-C, if needed later, would be the place to discuss broader policy changes around dynamic-shape profiling, batching, or async execution.
