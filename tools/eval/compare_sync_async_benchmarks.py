#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Compare synchronous and asynchronous TensorRT benchmark summaries.")
  parser.add_argument(
      "--sync-summary",
      required=True,
      help="Path to the sync benchmark summary JSON.")
  parser.add_argument(
      "--async-summary",
      required=True,
      help="Path to the async benchmark summary JSON.")
  parser.add_argument(
      "--output",
      required=True,
      help="Path to the output Markdown comparison file.")
  parser.add_argument(
      "--title",
      default="H5 Sync vs Async TensorRT Benchmark",
      help="Optional markdown title.")
  return parser.parse_args()


def load_json(path: Path) -> dict:
  with path.open() as handle:
    return json.load(handle)


def require_key(payload: dict, key: str, source: str) -> None:
  if key not in payload:
    raise ValueError(f"{source} is missing required key '{key}'.")


def read_sync_stage_mean(payload: dict, stage: str) -> float:
  latency_ms = payload.get("latency_ms")
  if isinstance(latency_ms, dict) and stage in latency_ms:
    stage_payload = latency_ms[stage]
    if "mean_ms" not in stage_payload:
      raise ValueError(f"sync summary is missing latency_ms.{stage}.mean_ms.")
    return float(stage_payload["mean_ms"])

  flat_key_map = {
      "preprocess": "preprocess_mean_ms",
      "inference": "inference_mean_ms",
      "postprocess": "postprocess_mean_ms",
      "total": "total_mean_ms",
  }
  flat_key = flat_key_map[stage]
  if flat_key not in payload:
    raise ValueError(f"sync summary is missing required key '{flat_key}'.")
  return float(payload[flat_key])


def read_sync_value(payload: dict, key: str, source: str) -> float:
  require_key(payload, key, source)
  return float(payload[key])


def read_async_value(payload: dict, key: str, source: str) -> float:
  require_key(payload, key, source)
  return float(payload[key])


def main() -> int:
  args = parse_args()
  sync_path = Path(args.sync_summary)
  async_path = Path(args.async_summary)
  output_path = Path(args.output)

  if not sync_path.exists():
    print(f"error: sync summary not found: {sync_path}", file=sys.stderr)
    return 1

  if not async_path.exists():
    print(f"error: async summary not found: {async_path}", file=sys.stderr)
    return 1

  try:
    sync_summary = load_json(sync_path)
    async_summary = load_json(async_path)

    for key in ("image_count", "fps", "total_time_ms", "total_detections"):
      require_key(sync_summary, key, str(sync_path))
    for key in (
        "requested_images",
        "processed_images",
        "failed_images",
        "total_detections",
        "wall_time_ms",
        "throughput_fps",
        "queue_capacity",
        "preprocess_workers",
        "infer_workers",
        "preprocess_mean_ms",
        "inference_mean_ms",
        "postprocess_mean_ms",
        "total_stage_mean_ms",
    ):
      require_key(async_summary, key, str(async_path))
  except (ValueError, json.JSONDecodeError) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 1

  sync_fps_value = float(sync_summary["fps"])
  async_fps_value = float(async_summary["throughput_fps"])
  speedup = 0.0 if sync_fps_value <= 0.0 else async_fps_value / sync_fps_value

  sync_wall = float(sync_summary["total_time_ms"])
  async_wall = float(async_summary["wall_time_ms"])
  wall_reduction = 0.0 if sync_wall <= 0.0 else (sync_wall - async_wall) / sync_wall * 100.0

  sync_total_detections = int(sync_summary["total_detections"])
  async_total_detections = int(async_summary["total_detections"])
  detection_match = sync_total_detections == async_total_detections
  processed_count_match = int(sync_summary["image_count"]) == int(async_summary["processed_images"])
  failed_zero = int(async_summary["failed_images"]) == 0

  if output_path.parent != Path("."):
    output_path.parent.mkdir(parents=True, exist_ok=True)

  rows = [
      f"# {args.title}",
      "",
      "| metric | sync | async | diff / note |",
      "| --- | ---: | ---: | ---: |",
      f"| sync_fps | {sync_fps_value:.6f} | - | - |",
      f"| async_throughput_fps | - | {async_fps_value:.6f} | - |",
      f"| throughput_speedup | - | - | {speedup:.6f} |",
      f"| sync_wall_time_ms | {sync_wall:.6f} | - | - |",
      f"| async_wall_time_ms | - | {async_wall:.6f} | - |",
      f"| wall_time_reduction_percent | - | - | {wall_reduction:.6f} |",
      f"| sync_total_detections | {sync_total_detections} | - | - |",
      f"| async_total_detections | - | {async_total_detections} | - |",
      f"| detection_count_match | - | - | {'true' if detection_match else 'false'} |",
      f"| processed_count_match | - | - | {'true' if processed_count_match else 'false'} |",
      f"| async_failed_images_zero | - | - | {'true' if failed_zero else 'false'} |",
      "",
      "| stage | sync mean ms | async stage mean ms | note |",
      "| --- | ---: | ---: | --- |",
      f"| preprocess | {read_sync_stage_mean(sync_summary, 'preprocess'):.6f} | {read_async_value(async_summary, 'preprocess_mean_ms', str(async_path)):.6f} | - |",
      f"| inference | {read_sync_stage_mean(sync_summary, 'inference'):.6f} | {read_async_value(async_summary, 'inference_mean_ms', str(async_path)):.6f} | - |",
      f"| postprocess | {read_sync_stage_mean(sync_summary, 'postprocess'):.6f} | {read_async_value(async_summary, 'postprocess_mean_ms', str(async_path)):.6f} | - |",
      "",
      "Async throughput improves multi-frame throughput; it does not necessarily reduce per-frame stage latency.",
      "",
  ]

  output_path.write_text("\n".join(rows))
  print(f"Wrote sync/async benchmark comparison: {output_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
