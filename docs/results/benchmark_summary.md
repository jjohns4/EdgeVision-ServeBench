# Benchmark Summary

Results in this file were measured on a local Ubuntu 22.04 + NVIDIA GPU environment. They are representative of that environment only.

## Static TRT 640 Sync Benchmark

Source: `artifacts/logs/benchmark/trt_sync_benchmark_50_summary.json`

| metric | value |
| --- | ---: |
| backend | `tensorrt` |
| model_name | `yolo11s` |
| image_count | `50` |
| total_detections | `302` |
| total_time_ms | `464.623811` |
| fps | `107.613942` |
| mean_latency_ms | `9.292476` |
| preprocess_mean_ms | `4.629849` |
| inference_mean_ms | `2.894120` |
| postprocess_mean_ms | `1.765132` |
| tensor_pack_mean_ms | `2.967852` |

## CPU Tensor Pack Optimization

The tensor pack path was the main preprocess bottleneck. The optimized CPU loop fuses BGR-to-RGB conversion, normalization, and CHW packing with row-pointer access.

| stage | before optimization | after optimization |
| --- | ---: | ---: |
| tensor_pack_mean_ms | about `8.8-9.0` ms | `2.967852` ms |
| preprocess_mean_ms | about `10` ms | `4.629849` ms |

## Dynamic Shape Benchmark Coverage

The dynamic shape pipeline uses the 320 / 640 / 1280 profile contract. The comparison command is the source of truth for the numeric report, and the generated summary JSONs are kept local rather than committed.

| input_size | benchmark config | note |
| --- | --- | --- |
| 320 | `configs/demo/trt_dynamic_320_benchmark.yaml` | expected to be faster than 640 on the same GPU and engine family |
| 640 | `configs/demo/trt_dynamic_640_benchmark.yaml` | baseline dynamic profile point |
| 1280 | `configs/demo/trt_dynamic_1280_benchmark.yaml` | expected to be slower than 640 because input work scales up |

Generate the Markdown report locally with:

```bash
python3 tools/eval/compare_dynamic_shape_benchmarks.py \
  --summary-320 artifacts/logs/benchmark/trt_dynamic_320_summary.json \
  --summary-640 artifacts/logs/benchmark/trt_dynamic_640_summary.json \
  --summary-1280 artifacts/logs/benchmark/trt_dynamic_1280_summary.json \
  --output artifacts/logs/benchmark/trt_dynamic_shape_comparison.md
```

## Sync vs Async 500 Image Comparison

Source: `artifacts/logs/benchmark/trt_sync_async_500_comparison.md`

| metric | value |
| --- | ---: |
| sync_fps | `116.021298` |
| async_throughput_fps | `187.040269` |
| throughput_speedup | `1.612120` |
| sync_wall_time_ms | `4309.553579` |
| async_wall_time_ms | `2673.221140` |
| wall_time_reduction_percent | `37.969883` |
| sync_total_detections | `2893` |
| async_total_detections | `2893` |
| detection_count_match | `true` |
| processed_count_match | `true` |
| async_failed_images_zero | `true` |

| stage | sync mean ms | async mean ms |
| --- | ---: | ---: |
| preprocess | `4.587748` | `5.334738` |
| inference | `2.275858` | `2.406638` |
| postprocess | `1.752203` | `1.772293` |

Async throughput improves multi-frame throughput; it does not necessarily reduce per-frame stage latency.
