# Phase 3B TensorRT Engine Artifact

## Scope boundary

Phase 3B formalizes TensorRT FP16 engine generation as an offline reproducible artifact flow.
It does not change runtime behavior, does not change `SyncRunner`, and does not integrate engine building into the C++ SDK.

## Runtime boundary

The TensorRT runtime remains load-only.
`SyncRunner::Initialize()` only loads an already generated engine from `model.engine_path`.

That separation is intentional:

- engine build is slower and environment-sensitive
- engine generation depends on local TensorRT / CUDA / GPU setup
- runtime initialization should stay deterministic and focused on load-only inference
- build-if-missing would mix artifact production with runtime behavior and make deployment less explicit

## Default artifact contract

- Default ONNX path:
  `artifacts/models/yolo11s.onnx`
- Default engine path:
  `artifacts/engines/yolo11s_fp16.engine`
- Default precision:
  `FP16`
- Current YOLO11s ONNX input shape:
  static `1x3x640x640`
- Default tool:
  `trtexec`

The helper assumes the project-standard Ultralytics YOLO11s ONNX artifact.
Because the current ONNX artifact is static-shape, the default build command does not pass `--shapes`.
Input shape is taken directly from the ONNX artifact itself.

## Build helper

Use:

```bash
bash tools/export/build_yolo11s_trt_engine.sh
```

Optional positional overrides:

```bash
bash tools/export/build_yolo11s_trt_engine.sh \
  /abs/path/to/yolo11s.onnx \
  /abs/path/to/yolo11s_fp16.engine
```

The helper checks:

- `trtexec` exists in `PATH`
- the ONNX artifact exists
- the output directory exists or can be created
- the final engine artifact was actually written

## Rebuild flow

Typical rebuild sequence:

```bash
python3 tools/export/export_yolo11s_onnx.py
bash tools/export/build_yolo11s_trt_engine.sh
```

The resulting default `trtexec` invocation is effectively:

```bash
trtexec \
  --onnx=artifacts/models/yolo11s.onnx \
  --saveEngine=artifacts/engines/yolo11s_fp16.engine \
  --fp16
```

No `--shapes` flag is passed in the default flow because the current YOLO11s ONNX artifact already fixes the input shape.

## Post-build validation

After the engine is generated, validate the artifact and the existing load-only runtime path:

```bash
ls -lh artifacts/engines/yolo11s_fp16.engine
./build/bin/ev_detect_image configs/demo/step2b_trt_demo.yaml
./build/bin/ev_benchmark configs/demo/phase3a_trt_benchmark.yaml
```

## Phase boundary

This step increases deployment reproducibility by turning the TensorRT engine into a documented project artifact instead of an implicit local side product.
It still does not introduce runtime engine building, INT8, dynamic shape profiles, calibration, or video demo work.
