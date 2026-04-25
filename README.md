# EdgeVision-SDK

EdgeVision-SDK 是一个基于 C++17 / CMake 的视觉推理 SDK，围绕 YOLO11s 目标检测模型，提供从 ONNX 模型导出、TensorRT engine 构建、双后端推理、COCO 正确性验证、阶段级 profiling、dynamic shape benchmark 到异步流水线吞吐对比的完整工程闭环。

项目主路径以 TensorRT FP16 推理为核心，同时提供 ONNX Runtime 后端作为一致性验证与对照基线。SDK 面向 Linux x86 + NVIDIA GPU 环境，强调可编译、可运行、可 benchmark、可复现和可展示。

---

## 核心亮点

- **统一 C++ SDK API**  
  通过 `SyncRunner` 封装单图同步推理流程，通过 `AsyncRunner` 封装图片序列异步流水线流程，CLI 示例程序基于同一套配置系统运行。

- **ONNX Runtime / TensorRT 双后端**  
  同一套 YAML 配置和 SDK 调用入口支持 ONNX Runtime 与 TensorRT 后端切换，便于进行正确性验证、性能对比和 backend consistency 检查。

- **可复现模型工件链路**  
  提供 YOLO11s ONNX 导出脚本、TensorRT static FP16 engine 构建脚本、dynamic ONNX 导出脚本与 dynamic FP16 engine 构建脚本。

- **COCO val2017 正确性验证**  
  提供 COCO prediction JSON 导出工具和 COCOeval wrapper，用于验证 ONNX Runtime、TensorRT static engine、TensorRT dynamic engine 的检测正确性。

- **阶段级 profiling**  
  benchmark 输出拆分为 image load、resize / letterbox、tensor pack、inference、postprocess、visualization 和 total latency，便于定位 pipeline 瓶颈。

- **TensorRT runtime hot-path 优化**  
  TensorRT backend 复用持久化 device input / output buffers，将 GPU buffer 生命周期从每帧推理热路径中移出，降低 runtime overhead。

- **CPU tensor packing 热路径优化**  
  将 BGR→RGB、归一化和 HWC→CHW 打包融合为一次基于行指针的 CPU 遍历，减少中间 `cv::Mat`、`convertTo` 和 `Mat::at<>` 热路径访问。

- **TensorRT dynamic shape 支持**  
  单个 dynamic FP16 engine 覆盖 320 / 640 / 1280 三种输入尺寸，runtime 根据配置设置 input shape，并在 shape binding 后解析 output shape。

- **AsyncRunner 异步流水线**  
  基于 C++ 线程、条件变量与 bounded queue 实现 source → preprocess → TensorRT infer / postprocess → sink 的多帧流水线，提高图片序列吞吐能力。

---

## 项目结构

```text
include/edgevision/          SDK 公共头文件
src/core/                    配置解析与内部通用结构
src/preprocess/              图像读取、letterbox、tensor packing
src/postprocess/             YOLO 后处理、NMS、可视化
src/backends/onnxruntime/    ONNX Runtime backend
src/backends/tensorrt/       TensorRT backend
src/runners/                 SyncRunner / AsyncRunner
apps/                        CLI 示例程序
configs/                     YAML 配置
tools/export/                ONNX 导出与 TensorRT engine 构建脚本
tools/eval/                  COCOeval、benchmark 对比与 summary 校验脚本
docs/                        架构说明与结果汇总
artifacts/                   本地生成的模型、engine、日志和输出
data/                        本地数据集目录
```

---

## 环境要求

推荐环境：

- Ubuntu 22.04
- NVIDIA GPU
- CMake 3.22+
- OpenCV 4.x
- TensorRT 10.x
- ONNX Runtime C++ API
- Python 3.10+
- pycocotools

示例环境变量：

```bash
export TENSORRT_ROOT=$HOME/opt/TensorRT-10.11.0.33
export TENSORRT_LIB_DIR=$TENSORRT_ROOT/targets/x86_64-linux-gnu/lib

export ONNXRUNTIME_ROOT=$HOME/opt/onnxruntime
export ONNXRUNTIME_LIB_DIR=$ONNXRUNTIME_ROOT/lib

export LD_LIBRARY_PATH=$TENSORRT_LIB_DIR:$ONNXRUNTIME_LIB_DIR:$LD_LIBRARY_PATH
```

---

## 构建

```bash
cmake -S . -B build
cmake --build build -j4
```

构建完成后，主要 CLI 程序位于：

```text
build/bin/ev_detect_image
build/bin/ev_export_coco
build/bin/ev_benchmark
build/bin/ev_async_benchmark
```

---

## 模型与 engine 工件

### 导出 YOLO11s ONNX

```bash
python3 tools/export/export_yolo11s_onnx.py
```

生成：

```text
artifacts/models/yolo11s.onnx
```

### 构建 TensorRT static FP16 engine

```bash
bash tools/export/build_yolo11s_trt_engine.sh
```

生成：

```text
artifacts/engines/yolo11s_fp16.engine
```

### 导出 dynamic ONNX

```bash
python3 tools/export/export_yolo11s_onnx.py --dynamic
```

生成：

```text
artifacts/models/yolo11s_dynamic.onnx
```

### 构建 TensorRT dynamic FP16 engine

```bash
bash tools/export/build_yolo11s_dynamic_trt_engine.sh
```

生成：

```text
artifacts/engines/yolo11s_dynamic_fp16.engine
```

dynamic profile：

```text
min: 1x3x320x320
opt: 1x3x640x640
max: 1x3x1280x1280
```

---

## 单图推理

### ONNX Runtime

```bash
./build/bin/ev_detect_image configs/demo/ort_demo.yaml
```

### TensorRT static FP16

```bash
./build/bin/ev_detect_image configs/demo/trt_demo.yaml
```

### TensorRT dynamic shape

```bash
./build/bin/ev_detect_image configs/demo/trt_dynamic_320_demo.yaml
./build/bin/ev_detect_image configs/demo/trt_dynamic_640_demo.yaml
./build/bin/ev_detect_image configs/demo/trt_dynamic_1280_demo.yaml
```

---

## COCO 正确性验证

### 导出 prediction JSON

```bash
./build/bin/ev_export_coco configs/demo/ort_coco_eval_full.yaml
./build/bin/ev_export_coco configs/demo/trt_coco_eval_full.yaml
./build/bin/ev_export_coco configs/demo/trt_dynamic_640_coco_eval_full.yaml
```

### 运行 COCOeval

```bash
python3 tools/eval/eval_coco_detection.py \
  --annotations data/coco/annotations/annotations/instances_val2017.json \
  --predictions artifacts/outputs/coco_trt_full/instances_val2017_predictions.json
```

代表性 TensorRT static 640 full COCO 结果：

```text
AP@[0.50:0.95] = 0.4058
AP@0.50        = 0.5384
AP@0.75        = 0.4398
AP_small       = 0.2050
AP_medium      = 0.4490
AP_large       = 0.5939
AR@100         = 0.4622
```

---

## Benchmark

### ONNX Runtime / TensorRT static benchmark

```bash
./build/bin/ev_benchmark configs/demo/ort_benchmark.yaml
./build/bin/ev_benchmark configs/demo/trt_benchmark.yaml
```

### 预加载 benchmark

```bash
./build/bin/ev_benchmark configs/demo/trt_preload_benchmark.yaml
```

预加载模式用于隔离 image load / JPEG decode 开销，便于观察纯 preprocess、inference 与 postprocess 的耗时组成。

---

## TensorRT dynamic shape benchmark

```bash
./build/bin/ev_benchmark configs/demo/trt_dynamic_320_benchmark.yaml
./build/bin/ev_benchmark configs/demo/trt_dynamic_640_benchmark.yaml
./build/bin/ev_benchmark configs/demo/trt_dynamic_1280_benchmark.yaml
```

生成对比表：

```bash
python3 tools/eval/compare_dynamic_shape_benchmarks.py \
  --summary-320 artifacts/logs/benchmark/trt_dynamic_320_summary.json \
  --summary-640 artifacts/logs/benchmark/trt_dynamic_640_summary.json \
  --summary-1280 artifacts/logs/benchmark/trt_dynamic_1280_summary.json \
  --output artifacts/logs/benchmark/trt_dynamic_shape_comparison.md
```

代表性结果：

| Input Size | Preprocess Mean (ms) | Inference Mean (ms) | Postprocess Mean (ms) | Total Mean (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 320×320 | 2.341 | 1.762 | 0.515 | 4.621 | 216.390 |
| 640×640 | 4.615 | 2.973 | 1.775 | 9.366 | 106.773 |
| 1280×1280 | 14.940 | 9.121 | 7.368 | 31.442 | 31.805 |

---

## AsyncRunner 异步流水线

AsyncRunner 面向图片序列吞吐场景，内部使用 bounded queue 将 pipeline 拆为：

```text
source -> preprocess -> TensorRT infer/postprocess -> sink
```

运行 50 图 benchmark：

```bash
./build/bin/ev_benchmark configs/demo/trt_sync_benchmark_50.yaml
./build/bin/ev_async_benchmark configs/demo/trt_async_benchmark_50.yaml
```

运行 500 图 benchmark：

```bash
./build/bin/ev_benchmark configs/demo/trt_sync_benchmark_500.yaml
./build/bin/ev_async_benchmark configs/demo/trt_async_benchmark_500.yaml
```

生成 sync / async 对比表：

```bash
python3 tools/eval/compare_sync_async_benchmarks.py \
  --sync-summary artifacts/logs/benchmark/trt_sync_benchmark_500_summary.json \
  --async-summary artifacts/logs/benchmark/trt_async_benchmark_500_summary.json \
  --output artifacts/logs/benchmark/trt_sync_async_500_comparison.md
```

验证 async summary：

```bash
python3 tools/eval/validate_async_summary.py \
  --summary artifacts/logs/benchmark/trt_async_benchmark_500_summary.json \
  --require-no-failures
```

代表性 500 图结果：

| Mode | Images | Total Detections | Wall Time (ms) | FPS / Throughput FPS | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| SyncRunner | 500 | 2893 | 4309.55 | 116.02 | 1.00× |
| AsyncRunner | 500 | 2893 | 2673.22 | 187.04 | 1.61× |

AsyncRunner 提升的是多帧吞吐能力；单帧 stage latency 与 pipeline wall-clock throughput 是两个独立指标。

---

## 性能优化摘要

### CPU tensor pack 优化

| Metric | 优化前 | 优化后 |
| --- | ---: | ---: |
| tensor_pack_mean_ms | 8.8–9.0 | 2.85–3.00 |
| preprocess_mean_ms | 10.7 | 4.56–4.63 |
| total_mean_ms | 15.3 | 9.25–9.36 |
| FPS | 65–70 | 107–108 |

优化方式：

- 基于 `cv::Mat::ptr<cv::Vec3b>()` 按行读取 letterboxed BGR 图像
- 单次循环完成 BGR→RGB、`/255` normalize、HWC→CHW packing
- 直接写入 CHW float tensor plane
- 减少中间 Mat 与热路径随机访问

### TensorRT runtime 优化

TensorRT backend 使用持久化 device buffers：

- input / output device buffer 按 capacity 复用
- shape 变化时按需扩容
- 推理热路径聚焦 H2D copy、enqueue、D2H copy、stream sync
- static engine 与 dynamic engine 共享同一套 runtime buffer 管理策略

---

## 结果说明

以上性能数据来自本地 Ubuntu 22.04 + NVIDIA GPU 环境，主要用于展示该项目在同一环境下的 backend consistency、runtime profiling、dynamic shape 和 async pipeline 行为。不同 GPU、TensorRT 版本、OpenCV 构建方式和 CPU 配置会影响绝对延迟，建议以仓库内 benchmark 工具在目标环境重新生成结果表。

