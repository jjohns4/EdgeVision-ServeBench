#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Validate an AsyncRunner benchmark summary JSON.")
  parser.add_argument(
      "--summary",
      required=True,
      help="Path to the async summary JSON.")
  parser.add_argument(
      "--require-no-failures",
      action="store_true",
      help="Require failed_images to be zero.")
  return parser.parse_args()


def load_json(path: Path) -> dict:
  with path.open() as handle:
    return json.load(handle)


def require_key(payload: dict, key: str, source: str) -> None:
  if key not in payload:
    raise ValueError(f"{source} is missing required key '{key}'.")


def as_int(payload: dict, key: str, source: str) -> int:
  require_key(payload, key, source)
  value = payload[key]
  if not isinstance(value, int):
    raise ValueError(f"{source} key '{key}' must be an integer.")
  return value


def as_float(payload: dict, key: str, source: str) -> float:
  require_key(payload, key, source)
  value = payload[key]
  if not isinstance(value, (int, float)):
    raise ValueError(f"{source} key '{key}' must be numeric.")
  return float(value)


def main() -> int:
  args = parse_args()
  path = Path(args.summary)

  if not path.exists():
    print(f"error: summary not found: {path}", file=sys.stderr)
    return 1

  try:
    payload = load_json(path)
    source = str(path)
    required_keys = (
        "backend",
        "model_name",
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
    )
    for key in required_keys:
      require_key(payload, key, source)

    requested_images = as_int(payload, "requested_images", source)
    processed_images = as_int(payload, "processed_images", source)
    failed_images = as_int(payload, "failed_images", source)
    total_detections = as_int(payload, "total_detections", source)
    wall_time_ms = as_float(payload, "wall_time_ms", source)
    throughput_fps = as_float(payload, "throughput_fps", source)
    queue_capacity = as_int(payload, "queue_capacity", source)
    preprocess_workers = as_int(payload, "preprocess_workers", source)
    infer_workers = as_int(payload, "infer_workers", source)

    if requested_images <= 0:
      raise ValueError("requested_images must be > 0.")
    if processed_images < 0:
      raise ValueError("processed_images must be >= 0.")
    if failed_images < 0:
      raise ValueError("failed_images must be >= 0.")
    if processed_images + failed_images > requested_images:
      raise ValueError("processed_images + failed_images must be <= requested_images.")
    if args.require_no_failures and failed_images != 0:
      raise ValueError("failed_images must be 0 when --require-no-failures is set.")
    if throughput_fps <= 0.0:
      raise ValueError("throughput_fps must be > 0.")
    if wall_time_ms <= 0.0:
      raise ValueError("wall_time_ms must be > 0.")
    if queue_capacity <= 0:
      raise ValueError("queue_capacity must be > 0.")
    if preprocess_workers != 1:
      raise ValueError("preprocess_workers must be 1.")
    if infer_workers != 1:
      raise ValueError("infer_workers must be 1.")
    if total_detections < 0:
      raise ValueError("total_detections must be >= 0.")

    for key in ("preprocess_mean_ms", "inference_mean_ms", "postprocess_mean_ms", "total_stage_mean_ms"):
      if as_float(payload, key, source) < 0.0:
        raise ValueError(f"{key} must be >= 0.")

  except (ValueError, json.JSONDecodeError) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 1

  print(
      f"Async summary validation passed: {path} "
      f"(requested={requested_images}, processed={processed_images}, failed={failed_images})"
  )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
