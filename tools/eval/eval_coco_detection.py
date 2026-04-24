#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Run COCOeval for detection predictions.")
  parser.add_argument(
      "--annotations",
      required=True,
      help="Path to instances_val2017.json.")
  parser.add_argument(
      "--predictions",
      required=True,
      help="Path to COCO detection prediction JSON.")
  parser.add_argument(
      "--eval-image-ids-from-predictions",
      action="store_true",
      help="Restrict COCOeval to the unique image_id values present in predictions.")
  return parser.parse_args()


def load_prediction_image_ids(predictions_path: Path) -> list[int]:
  with predictions_path.open() as handle:
    predictions = json.load(handle)

  if not isinstance(predictions, list):
    raise ValueError("prediction JSON must be a JSON array.")

  if not predictions:
    raise ValueError(
        "prediction JSON is an empty array; no detections are available for evaluation.")

  image_ids = set()
  for index, record in enumerate(predictions):
    if not isinstance(record, dict):
      raise ValueError(
          f"prediction record at index {index} is not a JSON object.")
    if "image_id" not in record:
      raise ValueError(
          f"prediction record at index {index} is missing required key 'image_id'.")
    image_ids.add(int(record["image_id"]))

  return sorted(image_ids)


def main() -> int:
  args = parse_args()
  annotations_path = Path(args.annotations)
  predictions_path = Path(args.predictions)

  if not annotations_path.exists():
    print(f"error: annotations file not found: {annotations_path}", file=sys.stderr)
    return 1

  if not predictions_path.exists():
    print(f"error: prediction file not found: {predictions_path}", file=sys.stderr)
    return 1

  try:
    prediction_image_ids = load_prediction_image_ids(predictions_path)
  except (ValueError, json.JSONDecodeError) as exc:
    print(f"error: {exc}", file=sys.stderr)
    return 1

  try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
  except ImportError as exc:
    print(
        "error: pycocotools is not installed in the current Python environment.",
        file=sys.stderr,
    )
    print(f"detail: {exc}", file=sys.stderr)
    return 1

  coco_gt = COCO(str(annotations_path))
  coco_dt = coco_gt.loadRes(str(predictions_path))

  evaluator = COCOeval(coco_gt, coco_dt, "bbox")
  if args.eval_image_ids_from_predictions:
    evaluator.params.imgIds = prediction_image_ids
    print(f"Evaluating image count: {len(prediction_image_ids)}")
  evaluator.evaluate()
  evaluator.accumulate()
  evaluator.summarize()

  metric_names = [
      "AP@[0.50:0.95]",
      "AP@0.50",
      "AP@0.75",
      "AP_small",
      "AP_medium",
      "AP_large",
      "AR@1",
      "AR@10",
      "AR@100",
      "AR_small",
      "AR_medium",
      "AR_large",
  ]

  print("\nCOCOeval summary:")
  for name, value in zip(metric_names, evaluator.stats):
    print(f"{name}: {value:.4f}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
