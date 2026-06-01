# EdgeVision-ServeBench

面向视觉模型部署场景的 C++ 推理服务 Runtime、性能压测与可观测系统。

EdgeVision-ServeBench 基于 C++17 / CMake / OpenCV / ONNX Runtime / TensorRT 构建，围绕视觉模型从离线推理到本地服务化运行的完整流程，提供推理后端封装、HTTP 推理服务、请求队列、Worker Pool、可选 Micro-batching、请求级延迟拆解、服务压测和实验报告输出能力。

项目使用 YOLO11s 与 COCO val2017 作为参考负载，用于稳定复现和观测 TensorRT / ONNX Runtime 在不同并发、worker、batch 配置下的推理性能与服务行为。

## 项目定位

EdgeVision-ServeBench 关注小模型视觉推理的工程化部署与性能分析，目标用户包括：

* 模型部署工程师：验证 ONNX / TensorRT engine 在本地服务中的真实表现；
* 算法工程师：分析模型推理链路中 preprocess、inference、postprocess 的耗时结构；
* AI 工程化学习者：理解推理服务中的 request queue、worker pool、timeout、metrics、micro-batching 等关键机制。

项目重点不在“支持更多模型”，而在于把一个视觉模型部署链路做成可运行、可压测、可观测、可复现、可解释的工程系统。

## 核心能力

### 1. 双后端推理链路

* 支持 ONNX Runtime 与 TensorRT 两类推理后端；
* 支持 TensorRT FP16 engine 加载、dynamic shape、device buffer 复用；
* 支持单图推理 sanity check；
* 支持离线同步 benchmark 与异步流水线 benchmark；
* 输出 preprocess / inference / postprocess / total latency 等阶段级 profiling 结果。

### 2. 本地推理服务 Runtime

`ev_serve` 提供轻量 HTTP 推理服务，支持：

* `GET /health`：服务健康检查；
* `GET /version`：后端、模型、输入尺寸信息；
* `POST /v1/infer`：单图推理请求；
* `GET /metrics`：服务计数器、延迟均值、队列状态、batch 统计信息。

服务端实现了有界请求队列、请求超时、队列满拒绝、错误请求处理和 request-level latency breakdown。

### 3. Worker Pool 并发实验

服务支持 `workers=1/2/4` 配置。每个 worker 独立持有自己的 `SyncRunner`、TensorRT execution context、CUDA stream 和 device buffer，避免多个线程共享 TensorRT mutable runtime state。

配合 `ev_bench_client` 与 `worker_pool_report.py`，可以分析不同 worker 数下的：

* QPS；
* P50 / P95 / P99；
* queue wait；
* failure rate；
* timeout / queue full；
* worker 扩展收益与尾延迟波动。

### 4. 可选 Micro-batching 吞吐模式

服务支持显式开启 worker-local micro-batching。该模式使用 batch-capable TensorRT engine 与真实 `RunBatch()`，将多个 HTTP 小请求在 `max_batch_size / max_wait_ms` 约束下合并为一次 batch inference。

该能力用于分析吞吐优先场景下的 trade-off：

* 高并发下 batch size 是否能接近 max batch size；
* batch_wait 对 P95 / P99 的影响；
* QPS 是否提升；
* queue_wait 与 batch_wait 如何变化；
* micro-batching 是否适合当前 workload。

当前版本将 micro-batching 作为显式启用的吞吐模式，默认服务路径保持低延迟单请求语义。

### 5. Benchmark 与报告体系

所有运行结果统一输出到 `artifacts/runs/`，每次实验生成独立 run directory，常见文件包括：

```text
summary.json
latency.csv
comparison.csv
report.md
```

其中：

* `summary.json` 用于记录本次运行的结构化摘要；
* `latency.csv` 用于请求级延迟分析；
* `comparison.csv` 用于多配置横向对比；
* `report.md` 用于人工阅读和实验复盘。

支持的报告工具包括：

* `benchmark_matrix.py`：离线 benchmark 矩阵报告；
* `worker_pool_report.py`：workers=1/2/4 对比报告；
* `microbatch_report.py`：no-batch 与 micro-batch 对比报告。

## 系统工作流

### 离线 Benchmark Workflow

```text
配置 ONNX / TensorRT engine
→ ev_detect_image 单图验证
→ ev_benchmark 同步 benchmark
→ ev_async_benchmark 异步流水线 benchmark
→ 输出 stage latency 与 report.md
```

### Service Benchmark Workflow

```text
启动 ev_serve
→ curl /health /version /v1/infer /metrics
→ ev_bench_client 发起请求级压测
→ 记录 QPS、P50/P95/P99、queue wait、失败率
→ 生成 latency.csv 与 report.md
```

### Worker Pool Experiment Workflow

```text
workers=1 / 2 / 4 分别启动服务
→ 使用相同 bench_client_sweep 配置压测
→ worker_pool_report.py 汇总
→ 分析 queue wait、吞吐、尾延迟和稳定性
```

### Micro-batching Experiment Workflow

```text
构建 batch-capable TensorRT engine
→ ev_batch_sanity 验证 batch=1/2/4 输出语义
→ 启动 micro-batch 服务
→ ev_bench_client 压测
→ microbatch_report.py 对比 no-batch 与 micro-batch
→ 分析 batch_wait、batch size 分布、QPS 与尾延迟
```

## 快速开始

### 1. 构建项目

```bash
cmake -S . -B build
cmake --build build -j4
```

如果遇到 CMake cache source path mismatch，可清理旧 build 目录后重新构建：

```bash
rm -rf build
cmake -S . -B build
cmake --build build -j4
```

### 2. 单图推理验证

```bash
./build/bin/ev_detect_image configs/examples/trt_detect_image.yaml
```

### 3. 离线同步 Benchmark

```bash
./build/bin/ev_benchmark configs/benchmark/trt_sync_640.yaml
```

### 4. 离线异步 Benchmark

```bash
./build/bin/ev_async_benchmark configs/benchmark/trt_async_50.yaml
```

### 5. 启动本地推理服务

```bash
./build/bin/ev_serve configs/service/trt_service.yaml
```

另一个终端验证服务：

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/version

curl -s -X POST http://127.0.0.1:8080/v1/infer \
  -H "Content-Type: application/json" \
  -d '{"image_path":"data/coco/images/val2017/000000000139.jpg"}'

curl http://127.0.0.1:8080/metrics
```

### 6. 服务压测

Smoke benchmark：

```bash
./build/bin/ev_bench_client configs/service/bench_client_smoke.yaml
```

Concurrency sweep：

```bash
./build/bin/ev_bench_client configs/service/bench_client_sweep.yaml
```

### 7. Worker Pool 实验

分别启动不同 worker 配置：

```bash
./build/bin/ev_serve configs/service/trt_service.yaml
./build/bin/ev_serve configs/service/trt_service_workers2.yaml
./build/bin/ev_serve configs/service/trt_service_workers4.yaml
```

每次启动后运行：

```bash
./build/bin/ev_bench_client configs/service/bench_client_sweep.yaml
```

生成 workers 对比报告：

```bash
python3 tools/report/worker_pool_report.py \
  --run workers1=artifacts/runs/<workers1_service_sweep> \
  --run workers2=artifacts/runs/<workers2_service_sweep> \
  --run workers4=artifacts/runs/<workers4_service_sweep> \
  --name worker_pool_yolo11s_trt
```

### 8. Micro-batching 实验

先构建 batch-capable TensorRT engine：

```bash
tools/export/build_yolo11s_dynamic_b4_trt_engine.sh
```

验证 batch inference：

```bash
./build/bin/ev_batch_sanity configs/batch/yolo11s_batch_sanity.yaml
```

启动 micro-batch 服务：

```bash
./build/bin/ev_serve configs/service/trt_service_microbatch.yaml
```

运行压测：

```bash
./build/bin/ev_bench_client configs/service/bench_client_sweep.yaml
```

生成 no-batch / micro-batch 对比报告：

```bash
python3 tools/report/microbatch_report.py \
  --no-batch artifacts/runs/<no_batch_service_sweep> \
  --micro-batch artifacts/runs/<micro_batch_service_sweep> \
  --name yolo11s_trt_microbatch
```

## 配置目录

```text
configs/examples/
  trt_detect_image.yaml
  ort_detect_image.yaml

configs/benchmark/
  trt_sync_640.yaml
  trt_preload_640.yaml
  trt_dynamic_320.yaml
  trt_dynamic_640.yaml
  trt_dynamic_1280.yaml
  trt_async_50.yaml

configs/service/
  trt_service.yaml
  trt_service_workers2.yaml
  trt_service_workers4.yaml
  trt_service_microbatch.yaml
  bench_client_smoke.yaml
  bench_client_sweep.yaml

configs/batch/
  yolo11s_batch_sanity.yaml
```

## 输出目录

```text
artifacts/
  engines/        # TensorRT engine，本地生成
  models/         # ONNX 模型，本地生成或放置
  runs/           # benchmark 和 service run 输出
  logs/           # 运行日志
  outputs/        # 可视化或中间输出
```

`artifacts/runs/` 下的实验结果通常包含：

```text
summary.json
latency.csv
comparison.csv
report.md
```

建议先阅读 `report.md`，再使用 `summary.json`、`latency.csv` 或 `comparison.csv` 做进一步分析。

## 失败处理示例

服务端对常见失败场景提供明确返回或启动期校验：

| 场景                                       | 系统行为           |
| ---------------------------------------- | -------------- |
| image_path 不存在                           | HTTP 400       |
| JSON 缺失 image_path                       | HTTP 400       |
| 请求队列满                                    | HTTP 503       |
| 请求等待超时                                   | HTTP 504       |
| TensorRT engine 加载失败                     | 服务启动失败并返回非零退出码 |
| 非 batch-capable engine 启用 micro-batching | 启动期 fail fast  |
| workers>1 与 micro-batching 同时启用          | 启动期拒绝          |
| 非法 workers 配置                            | 配置校验失败         |


## 实验结论摘要

在当前 YOLO11s / TensorRT 参考负载下，实验结果体现出以下现象：

1. **Worker Pool 能缓解 single-worker 下的排队瓶颈。**
   当并发升高时，单 worker 服务的 queue wait 会明显增加；增加 worker 后，高并发下 queue wait 下降，QPS 有提升。但提升并非线性，尾延迟仍会受到 GPU 调度、CPU 线程调度和系统负载影响。

2. **Micro-batching 能真实形成 batch，并提供吞吐优先分析路径。**
   在并发足够时，batch size 能接近 max batch size，batch_wait 明显降低；低并发时 batch 不容易填满，会引入接近 max_wait_ms 的等待。因此 micro-batching 更适合作为吞吐优先模式，而不是默认低延迟路径。

3. **Benchmark 需要结合 QPS、P95/P99、queue_wait、batch_wait 和失败率共同判断。**
   单个 QPS 数字不能代表服务表现。尾延迟 spike、GPU 负载波动、batch 成形情况都会影响结论，因此项目通过 `latency.csv`、`comparison.csv` 和 `report.md` 保留可追溯证据。
