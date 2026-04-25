# Project Setup Notes

## Scope boundary

Step 1A only establishes a compilable synchronous single-image SDK skeleton.
It does not implement real preprocess, inference, postprocess, benchmarking, video flow, or async execution.

## Public API boundary

The public API is intentionally thin:

- `RuntimeConfig`
- `ModelConfig`
- `IoConfig`
- `AppConfig`
- `InputFrame`
- `Detection`
- `FrameResult`
- `StatusCode`
- `Status`
- `SyncRunner`

Public headers do not include TensorRT or ONNX Runtime headers.
Backend details stay inside CMake wiring and future internal implementation files.

## Build boundary

The top-level CMake validates the presence of OpenCV, yaml-cpp, TensorRT, and ONNX Runtime.
`TENSORRT_ROOT` and `ONNXRUNTIME_ROOT` can come from environment variables or CMake cache variables.
Optional `TENSORRT_LIB_DIR` and `ONNXRUNTIME_LIB_DIR` overrides are also supported for local layouts.

## Execution boundary

`SyncRunner::Initialize()` stores validated config only.
`SyncRunner::Run()` returns an empty `FrameResult` as a stubbed closed loop.
This keeps the sync single-image entry points stable for Step 1B and Step 1C without locking in backend internals too early.
