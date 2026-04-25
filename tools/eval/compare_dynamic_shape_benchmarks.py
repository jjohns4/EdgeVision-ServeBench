#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Compare dynamic-shape TensorRT benchmark summary JSON files.")
  parser.add_argument(
      "--summary-320",
      required=True,
      help="Path to the 320 benchmark summary JSON.")
  parser.add_argument(
      "--summary-640",
      required=True,
      help="Path to the 640 benchmark summary JSON.")
  parser.add_argument(
      "--summary-1280",
      required=True,
      help="Path to the 1280 benchmark summary JSON.")
  parser.add_argument(
      "--output",
      required=True,
      help="Path to the output Markdown file.")
  parser.add_argument(
      "--static-640",
      default=None,
      help="Optional path to the static 640 benchmark summary JSON.")
  return parser.parse_args()


def load_summary(path: Path) -> dict:
  with path.open() as handle:
    payload = json.load(handle)

  required_keys = (
      "image_count",
      "total_detections",
      "fps",
      "latency_ms",
  )
  for key in required_keys:
    if key not in payload:
      raise ValueError(f"{path} is missing required key '{key}'.")

  required_stages = (
      "preprocess",
      "tensor_pack",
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


def summarize_row(summary: dict, input_size: str) -> str:
  return (
      f"| {input_size} | {summary['image_count']} | "
      f"{stage_metric(summary, 'preprocess', 'mean_ms'):.6f} | "
      f"{stage_metric(summary, 'tensor_pack', 'mean_ms'):.6f} | "
      f"{stage_metric(summary, 'inference', 'mean_ms'):.6f} | "
      f"{stage_metric(summary, 'postprocess', 'mean_ms'):.6f} | "
      f"{stage_metric(summary, 'total', 'mean_ms'):.6f} | "
      f"{stage_metric(summary, 'total', 'p95_ms'):.6f} | "
      f"{summary['fps']:.6f} | "
      f"{summary['total_detections']} |"
  )


def main() -> int:
  args = parse_args()
  paths = {
      "320": Path(args.summary_320),
      "640": Path(args.summary_640),
      "1280": Path(args.summary_1280),
  }
  output_path = Path(args.output)
  static_path = Path(args.static_640) if args.static_640 else None

  summaries = {}
  for label, path in paths.items():
    if not path.exists():
      print(f"error: summary not found for {label}: {path}", file=sys.stderr)
      return 1
    try:
      summaries[label] = load_summary(path)
    except (ValueError, json.JSONDecodeError) as exc:
      print(f"error: {exc}", file=sys.stderr)
      return 1

  static_summary = None
  if static_path is not None:
    if not static_path.exists():
      print(f"error: static 640 summary not found: {static_path}", file=sys.stderr)
      return 1
    try:
      static_summary = load_summary(static_path)
    except (ValueError, json.JSONDecodeError) as exc:
      print(f"error: {exc}", file=sys.stderr)
      return 1

  if output_path.parent != Path("."):
    output_path.parent.mkdir(parents=True, exist_ok=True)

  rows = [
      "# Dynamic Shape Benchmark Comparison",
      "",
      "| input_size | image_count | preprocess mean_ms | tensor_pack mean_ms | inference mean_ms | postprocess mean_ms | total mean_ms | total p95_ms | fps | total_detections |",
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
      summarize_row(summaries["320"], "320"),
      summarize_row(summaries["640"], "640"),
      summarize_row(summaries["1280"], "1280"),
      "",
  ]

  if static_summary is not None:
    dynamic_640 = summaries["640"]
    rows.extend([
        "## Dynamic 640 vs Static 640",
        "",
        "| metric | dynamic 640 | static 640 | diff |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| total_mean_ms | {stage_metric(dynamic_640, 'total', 'mean_ms'):.6f} | "
            f"{stage_metric(static_summary, 'total', 'mean_ms'):.6f} | "
            f"{stage_metric(dynamic_640, 'total', 'mean_ms') - stage_metric(static_summary, 'total', 'mean_ms'):.6f} |"
        ),
        (
            f"| inference_mean_ms | {stage_metric(dynamic_640, 'inference', 'mean_ms'):.6f} | "
            f"{stage_metric(static_summary, 'inference', 'mean_ms'):.6f} | "
            f"{stage_metric(dynamic_640, 'inference', 'mean_ms') - stage_metric(static_summary, 'inference', 'mean_ms'):.6f} |"
        ),
        (
            f"| fps | {dynamic_640['fps']:.6f} | "
            f"{static_summary['fps']:.6f} | "
            f"{dynamic_640['fps'] - static_summary['fps']:.6f} |"
        ),
        "",
    ])

  output_path.write_text("\n".join(rows))
  print(f"Wrote dynamic shape benchmark comparison: {output_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
