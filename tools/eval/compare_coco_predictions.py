#!/usr/bin/env python3

import argparse
import json
import statistics
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Run a minimal ORT/TRT consistency smoke check on COCO prediction JSON files.")
  parser.add_argument(
      "--ort-predictions",
      required=True,
      help="Path to the ORT COCO prediction JSON.")
  parser.add_argument(
      "--trt-predictions",
      required=True,
      help="Path to the TensorRT COCO prediction JSON.")
  return parser.parse_args()


def load_predictions(path: Path) -> list[dict]:
  with path.open() as handle:
    payload = json.load(handle)

  if not isinstance(payload, list):
    raise ValueError(f"{path} must contain a JSON array.")

  for index, record in enumerate(payload):
    if not isinstance(record, dict):
      raise ValueError(f"{path} record at index {index} is not a JSON object.")
    for key in ("image_id", "category_id", "bbox", "score"):
      if key not in record:
        raise ValueError(f"{path} record at index {index} is missing key '{key}'.")

  return payload


def group_by_image(predictions: list[dict]) -> dict[int, list[dict]]:
  grouped: dict[int, list[dict]] = {}
  for record in predictions:
    image_id = int(record["image_id"])
    grouped.setdefault(image_id, []).append(record)
  return grouped


def top1_detection(records: list[dict]) -> dict | None:
  if not records:
    return None
  return max(records, key=lambda record: float(record["score"]))


def bbox_l1(lhs_bbox: list[float], rhs_bbox: list[float]) -> float:
  return sum(abs(float(lhs) - float(rhs)) for lhs, rhs in zip(lhs_bbox, rhs_bbox))


def summarize(values: list[float]) -> tuple[str, str]:
  if not values:
    return ("n/a", "n/a")
  return (f"{statistics.fmean(values):.6f}", f"{max(values):.6f}")


def main() -> int:
  args = parse_args()
  ort_path = Path(args.ort_predictions)
  trt_path = Path(args.trt_predictions)

  if not ort_path.exists():
    print(f"error: ORT prediction file not found: {ort_path}", file=sys.stderr)
    return 1

  if not trt_path.exists():
    print(f"error: TensorRT prediction file not found: {trt_path}", file=sys.stderr)
    return 1

  try:
    ort_predictions = load_predictions(ort_path)
    trt_predictions = load_predictions(trt_path)
  except (ValueError, json.JSONDecodeError) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 1

  ort_by_image = group_by_image(ort_predictions)
  trt_by_image = group_by_image(trt_predictions)

  ort_image_ids = set(ort_by_image.keys())
  trt_image_ids = set(trt_by_image.keys())
  common_image_ids = sorted(ort_image_ids & trt_image_ids)
  union_image_ids = sorted(ort_image_ids | trt_image_ids)

  detection_count_diffs: list[float] = []
  top1_score_diffs: list[float] = []
  top1_bbox_diffs: list[float] = []
  top1_category_matches = 0
  top1_comparable_images = 0

  for image_id in union_image_ids:
    ort_records = ort_by_image.get(image_id, [])
    trt_records = trt_by_image.get(image_id, [])
    detection_count_diffs.append(abs(len(ort_records) - len(trt_records)))

    ort_top1 = top1_detection(ort_records)
    trt_top1 = top1_detection(trt_records)
    if ort_top1 is None or trt_top1 is None:
      continue

    top1_comparable_images += 1
    top1_score_diffs.append(abs(float(ort_top1["score"]) - float(trt_top1["score"])))
    top1_bbox_diffs.append(bbox_l1(ort_top1["bbox"], trt_top1["bbox"]))
    if int(ort_top1["category_id"]) == int(trt_top1["category_id"]):
      top1_category_matches += 1

  detection_mean, detection_max = summarize(detection_count_diffs)
  score_mean, score_max = summarize(top1_score_diffs)
  bbox_mean, bbox_max = summarize(top1_bbox_diffs)
  if top1_comparable_images == 0:
    category_match_ratio = "n/a"
  else:
    category_match_ratio = f"{top1_category_matches / top1_comparable_images:.6f}"

  print("COCO consistency smoke check")
  print(f"common_image_count: {len(common_image_ids)}")
  print(f"ort_total_detections: {len(ort_predictions)}")
  print(f"trt_total_detections: {len(trt_predictions)}")
  print(f"per_image_detection_count_abs_diff_mean: {detection_mean}")
  print(f"per_image_detection_count_abs_diff_max: {detection_max}")
  print(f"top1_score_abs_diff_mean: {score_mean}")
  print(f"top1_score_abs_diff_max: {score_max}")
  print(f"top1_bbox_l1_diff_mean: {bbox_mean}")
  print(f"top1_bbox_l1_diff_max: {bbox_max}")
  print(f"top1_category_match_ratio: {category_match_ratio}")
  print(f"top1_comparable_image_count: {top1_comparable_images}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
