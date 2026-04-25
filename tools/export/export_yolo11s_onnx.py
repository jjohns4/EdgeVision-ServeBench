#!/usr/bin/env python3

import argparse
import shutil
import sys
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
  repo_root = Path(__file__).resolve().parents[2]
  parser = argparse.ArgumentParser(
      description="Export the frozen EdgeVision YOLO11s ONNX artifact.")
  parser.add_argument(
      "--weights",
      default="yolo11s.pt",
      help="Ultralytics YOLO11s source weights. Default: yolo11s.pt")
  parser.add_argument(
      "--output",
      default=None,
      help="Target ONNX path. Relative paths are resolved from the repo root. "
           "Defaults to the static artifact path unless --dynamic is set.")
  parser.add_argument(
      "--dynamic",
      action="store_true",
      help="Export a dynamic-shape ONNX artifact instead of the static default.")
  parser.add_argument(
      "--imgsz",
      type=int,
      default=640,
      help="Export image size. Default: 640")
  return parser.parse_args()


def resolve_output_path(raw_output: str) -> Path:
  repo_root = Path(__file__).resolve().parents[2]
  output_path = Path(raw_output)
  if not output_path.is_absolute():
    output_path = repo_root / output_path
  return output_path.resolve()


def main() -> int:
  args = parse_args()
  repo_root = Path(__file__).resolve().parents[2]
  default_static_output = repo_root / "artifacts/models/yolo11s.onnx"
  default_dynamic_output = repo_root / "artifacts/models/yolo11s_dynamic.onnx"
  output_value = args.output
  if output_value is None:
    output_value = str(default_dynamic_output if args.dynamic else default_static_output)
  output_path = resolve_output_path(output_value)

  if args.imgsz <= 0:
    print("error: --imgsz must be positive.", file=sys.stderr)
    return 1

  try:
    from ultralytics import YOLO
  except ImportError as exc:
    print(
        "error: ultralytics is not available in the current Python environment. "
        "Use the project helper env for export.",
        file=sys.stderr,
    )
    print(f"detail: {exc}", file=sys.stderr)
    return 1

  output_path.parent.mkdir(parents=True, exist_ok=True)

  try:
    with tempfile.TemporaryDirectory(prefix="edgevision_yolo11s_export_") as tmp_dir:
      export_root = Path(tmp_dir)
      model = YOLO(args.weights)
      exported_path = Path(
          model.export(
              format="onnx",
              imgsz=args.imgsz,
              simplify=True,
              dynamic=args.dynamic,
              project=str(export_root),
              name="yolo11s_export",
              exist_ok=True,
          ))

      if not exported_path.exists():
        print(
            f"error: Ultralytics export did not produce a file: {exported_path}",
            file=sys.stderr,
        )
        return 1

      shutil.copy2(exported_path, output_path)
  except Exception as exc:  # pragma: no cover - defensive CLI error path
    print(f"error: export failed: {exc}", file=sys.stderr)
    return 1

  if args.dynamic:
    print(f"Exported dynamic YOLO11s ONNX artifact: {output_path}")
  else:
    print(f"Exported YOLO11s ONNX artifact: {output_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
