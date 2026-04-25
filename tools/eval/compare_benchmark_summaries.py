#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Compare ORT and TensorRT benchmark summary JSON files.")
  parser.add_argument(
      "--ort-summary",
      required=True,
      help="Path to the ORT benchmark summary JSON.")
  parser.add_argument(
      "--trt-summary",
      required=True,
      help="Path to the TensorRT benchmark summary JSON.")
  parser.add_argument(
      "--output",
      required=True,
      help="Path to the output Markdown comparison file.")
  return parser.parse_args()


def load_summary(path: Path) -> dict:
  with path.open() as handle:
    payload = json.load(handle)

  required_keys = (
      "backend",
      "image_count",
      "fps",
      "total_detections",
      "latency_ms",
  )
  for key in required_keys:
    if key not in payload:
      raise ValueError(f"{path} is missing required key '{key}'.")

  required_stages = (
      "image_load",
      "resize_letterbox",
      "normalize_chw",
      "preprocess",
      "inference",
      "postprocess",
      "total",
  )
  for stage in required_stages:
    if stage not in payload["latency_ms"]:
      raise ValueError(f"{path} is missing latency_ms.{stage}.")
    for metric in ("mean_ms", "p95_ms"):
      if metric not in payload["latency_ms"][stage]:
        raise ValueError(f"{path} is missing latency_ms.{stage}.{metric}.")
  return payload


def stage_metric(summary: dict, stage: str, metric: str) -> float:
  return float(summary["latency_ms"][stage][metric])


def main() -> int:
  args = parse_args()
  ort_path = Path(args.ort_summary)
  trt_path = Path(args.trt_summary)
  output_path = Path(args.output)

  if not ort_path.exists():
    print(f"error: ORT summary not found: {ort_path}", file=sys.stderr)
    return 1

  if not trt_path.exists():
    print(f"error: TensorRT summary not found: {trt_path}", file=sys.stderr)
    return 1

  try:
    ort_summary = load_summary(ort_path)
    trt_summary = load_summary(trt_path)
  except (ValueError, json.JSONDecodeError) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 1

  if output_path.parent != Path("."):
    output_path.parent.mkdir(parents=True, exist_ok=True)

  markdown = "\n".join([
      "# Benchmark Comparison",
      "",
      "| backend | image_count | fps | image_load mean | image_load p95 | resize_letterbox mean | resize_letterbox p95 | normalize_chw mean | normalize_chw p95 | preprocess mean | preprocess p95 | inference mean | inference p95 | postprocess mean | postprocess p95 | total mean | total p95 | total_detections |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
      (
          f"| {ort_summary['backend']} | {ort_summary['image_count']} | "
          f"{ort_summary['fps']:.6f} | "
          f"{stage_metric(ort_summary, 'image_load', 'mean_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'image_load', 'p95_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'resize_letterbox', 'mean_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'resize_letterbox', 'p95_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'normalize_chw', 'mean_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'normalize_chw', 'p95_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'preprocess', 'mean_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'preprocess', 'p95_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'inference', 'mean_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'inference', 'p95_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'postprocess', 'mean_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'postprocess', 'p95_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'total', 'mean_ms'):.6f} | "
          f"{stage_metric(ort_summary, 'total', 'p95_ms'):.6f} | "
          f"{ort_summary['total_detections']} |"
      ),
      (
          f"| {trt_summary['backend']} | {trt_summary['image_count']} | "
          f"{trt_summary['fps']:.6f} | "
          f"{stage_metric(trt_summary, 'image_load', 'mean_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'image_load', 'p95_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'resize_letterbox', 'mean_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'resize_letterbox', 'p95_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'normalize_chw', 'mean_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'normalize_chw', 'p95_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'preprocess', 'mean_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'preprocess', 'p95_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'inference', 'mean_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'inference', 'p95_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'postprocess', 'mean_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'postprocess', 'p95_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'total', 'mean_ms'):.6f} | "
          f"{stage_metric(trt_summary, 'total', 'p95_ms'):.6f} | "
          f"{trt_summary['total_detections']} |"
      ),
      "",
  ])

  output_path.write_text(markdown)
  print(f"Wrote benchmark comparison: {output_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
