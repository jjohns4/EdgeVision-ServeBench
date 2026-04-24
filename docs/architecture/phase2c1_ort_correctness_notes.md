# Phase 2C1 ORT Correctness Notes

## Scope boundary

Phase 2C1 establishes the ORT baseline correctness path on COCO val2017.
It does not add TensorRT consistency checks, benchmark logic, video flow, or async execution.

## Outputs

- COCO prediction JSON path is configured through the sample YAML:
  `artifacts/outputs/coco_ort/instances_val2017_predictions.json`
- The Phase 2C1 sample config sets `eval.max_images: 3` so the default acceptance path is a small reproducible subset, not a forced full `val2017` sweep.
- The export app consumes COCO val2017 images and writes standard COCO detection JSON records:
  `image_id`, `category_id`, `bbox`, `score`
- If `eval.max_images` is missing, `0`, or negative, the exporter falls back to the full image directory.

## Category mapping

The exporter maps the model's 80 contiguous class indices to the standard COCO category ids:

`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]`

## Export command

```bash
./build/bin/ev_export_coco_ort configs/demo/phase2c1_ort_coco_eval.yaml
```

The exporter prints:

- `images_total`
- `max_images`
- `images_to_process`
- `prediction_json`
- `processed_images`
- `total_detections`

## COCOeval command

```bash
python3 tools/eval/eval_coco_detection.py \
  --annotations data/coco/annotations/annotations/instances_val2017.json \
  --predictions artifacts/outputs/coco_ort/instances_val2017_predictions.json
```

For the Phase 2C1 small-subset acceptance path, add:

```bash
python3 tools/eval/eval_coco_detection.py \
  --annotations data/coco/annotations/annotations/instances_val2017.json \
  --predictions artifacts/outputs/coco_ort/instances_val2017_predictions.json \
  --eval-image-ids-from-predictions
```

That limits `COCOeval` to the unique `image_id` values present in the prediction JSON and prints the current evaluation image count.
If the prediction JSON is `[]`, the helper exits with a clear error instead of silently producing a misleading summary.

## Phase boundary

This step validates small-subset plumbing for the ONNX Runtime baseline first.
It does not attempt TensorRT consistency or backend-to-backend comparison.
It is still Phase 2C1 correctness plumbing, not Phase 2C2 full-sweep comparison work.
