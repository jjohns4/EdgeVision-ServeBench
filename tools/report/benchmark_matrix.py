#!/usr/bin/env python3

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


COMPARISON_FIELDS = [
    "run_name",
    "mode",
    "backend",
    "model_name",
    "image_count",
    "processed_images",
    "failed_images",
    "fps",
    "throughput_fps",
    "total_mean_ms",
    "total_p95_ms",
    "image_load_mean_ms",
    "preprocess_mean_ms",
    "inference_mean_ms",
    "postprocess_mean_ms",
    "wall_time_ms",
    "queue_capacity",
    "report_md",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a benchmark matrix report from EdgeVision run summaries."
    )
    parser.add_argument(
        "--config",
        help="Matrix config YAML with matrix_name and runs entries.",
    )
    parser.add_argument(
        "--matrix-name",
        default="benchmark_matrix",
        help="Matrix name used when no config file is provided.",
    )
    parser.add_argument(
        "--summary",
        action="append",
        default=[],
        help="Summary path, or name=path. Can be repeated.",
    )
    parser.add_argument(
        "summaries",
        nargs="*",
        help="Additional summary paths, or name=path entries.",
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/runs",
        help="Root directory for generated matrix run directories.",
    )
    return parser.parse_args()


def sanitize_run_name(value: str) -> str:
    cleaned = []
    for character in value or "unknown":
        if character.isalnum() or character in ("-", "_"):
            cleaned.append(character)
        else:
            cleaned.append("_")
    return "".join(cleaned) or "unknown"


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def parse_summary_entry(entry: str) -> dict[str, str]:
    if "=" in entry:
        name, path = entry.split("=", 1)
        return {"name": name.strip(), "summary": path.strip()}
    path = entry.strip()
    summary_path = Path(path)
    run_name = summary_path.parent.name if summary_path.name == "summary.json" else summary_path.stem
    return {"name": run_name, "summary": path}


def parse_matrix_config(path: Path) -> tuple[str, list[dict[str, str]], list[str]]:
    warnings: list[str] = []
    matrix_name = path.stem
    runs: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise ValueError(f"failed to read config {path}: {exc}") from exc

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("matrix_name:"):
            matrix_name = stripped.split(":", 1)[1].strip().strip('"').strip("'")
            continue

        if stripped == "runs:":
            continue

        if stripped.startswith("- "):
            if current:
                runs.append(current)
            current = {}
            remainder = stripped[2:].strip()
            if remainder:
                if ":" not in remainder:
                    warnings.append(f"line {line_number}: ignored unsupported list item")
                    continue
                key, value = remainder.split(":", 1)
                current[key.strip()] = value.strip().strip('"').strip("'")
            continue

        if current is not None and ":" in stripped:
            key, value = stripped.split(":", 1)
            current[key.strip()] = value.strip().strip('"').strip("'")
            continue

        warnings.append(f"line {line_number}: ignored unsupported YAML line")

    if current:
        runs.append(current)

    normalized_runs = []
    for index, run in enumerate(runs, start=1):
        summary = run.get("summary", "").strip()
        name = run.get("name", "").strip()
        if not summary:
            warnings.append(f"run #{index}: missing summary path; skipped")
            continue
        if not name:
            name = Path(summary).parent.name
            warnings.append(f"run #{index}: missing name; using {name}")
        normalized_runs.append({"name": name, "summary": summary})

    return matrix_name, normalized_runs, warnings


def load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        with path.open() as handle:
            payload = json.load(handle)
    except OSError as exc:
        return None, f"failed to read {path}: {exc}"
    except json.JSONDecodeError as exc:
        return None, f"failed to parse {path}: {exc}"

    if not isinstance(payload, dict):
        return None, f"{path} is not a JSON object"
    return payload, None


def read_number(payload: dict[str, Any], key: str) -> Any:
    value = payload.get(key)
    if isinstance(value, (int, float)):
        return value
    return ""


def read_text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    return value if isinstance(value, str) else ""


def row_from_summary(run_name: str, summary_path: Path, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    mode = read_text(payload, "mode")
    if not mode:
        mode = "async_benchmark" if "throughput_fps" in payload else "benchmark"
        warnings.append(f"{run_name}: missing mode; inferred {mode}")

    processed_images = read_number(payload, "processed_images")
    image_count = read_number(payload, "image_count")
    if processed_images == "" and image_count != "":
        processed_images = image_count
    if image_count == "" and processed_images != "":
        image_count = processed_images

    fps = read_number(payload, "fps")
    throughput_fps = read_number(payload, "throughput_fps")
    if fps == "" and throughput_fps != "":
        fps = throughput_fps
    if throughput_fps == "" and fps != "":
        throughput_fps = fps

    total_mean_ms = read_number(payload, "total_mean_ms")
    if total_mean_ms == "":
        total_mean_ms = read_number(payload, "total_stage_mean_ms")
    total_p95_ms = read_number(payload, "total_p95_ms")

    report_md = read_text(payload, "report_md")
    if not report_md:
        candidate = summary_path.parent / "report.md"
        report_md = str(candidate) if candidate.exists() else ""

    row = {
        "run_name": run_name,
        "mode": mode,
        "backend": read_text(payload, "backend"),
        "model_name": read_text(payload, "model_name"),
        "image_count": image_count,
        "processed_images": processed_images,
        "failed_images": read_number(payload, "failed_images"),
        "fps": fps,
        "throughput_fps": throughput_fps,
        "total_mean_ms": total_mean_ms,
        "total_p95_ms": total_p95_ms,
        "image_load_mean_ms": read_number(payload, "image_load_mean_ms"),
        "preprocess_mean_ms": read_number(payload, "preprocess_mean_ms"),
        "inference_mean_ms": read_number(payload, "inference_mean_ms"),
        "postprocess_mean_ms": read_number(payload, "postprocess_mean_ms"),
        "wall_time_ms": read_number(payload, "wall_time_ms"),
        "queue_capacity": read_number(payload, "queue_capacity"),
        "report_md": report_md,
        "_summary_path": str(summary_path),
    }

    for key in ("backend", "model_name", "preprocess_mean_ms", "inference_mean_ms", "postprocess_mean_ms"):
        if row[key] == "":
            warnings.append(f"{run_name}: missing {key}")
    if mode == "async_benchmark" and row["total_p95_ms"] == "":
        warnings.append(f"{run_name}: total_p95_ms unavailable for async summary")
    return row, warnings


def format_cell(value: Any) -> str:
    if value == "" or value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in COMPARISON_FIELDS})


def numeric_values(rows: list[dict[str, Any]], key: str) -> list[tuple[str, float]]:
    values = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)):
            values.append((str(row["run_name"]), float(value)))
    return values


def bottleneck_notes(rows: list[dict[str, Any]]) -> list[str]:
    notes = []
    for row in rows:
        stage_values = {
            "image_load": row.get("image_load_mean_ms"),
            "preprocess": row.get("preprocess_mean_ms"),
            "inference": row.get("inference_mean_ms"),
            "postprocess": row.get("postprocess_mean_ms"),
        }
        numeric = {key: float(value) for key, value in stage_values.items() if isinstance(value, (int, float))}
        if not numeric:
            notes.append(f"- `{row['run_name']}` has no comparable stage mean fields.")
            continue
        stage, value = max(numeric.items(), key=lambda item: item[1])
        notes.append(f"- `{row['run_name']}` largest available stage mean is `{stage}` at {value:.6f} ms.")
    return notes


def dynamic_shape_notes(rows: list[dict[str, Any]]) -> list[str]:
    matched = []
    for row in rows:
        text = " ".join([str(row.get("run_name", "")), str(row.get("_summary_path", "")), str(row.get("report_md", ""))])
        for size in ("320", "640", "1280"):
            if size in text:
                matched.append((row["run_name"], size))
                break

    if not matched:
        return ["- No 320/640/1280 dynamic-shape run names were detected."]

    sizes = ", ".join(f"`{name}` -> {size}" for name, size in matched)
    return [
        f"- Detected possible dynamic-shape size markers: {sizes}.",
        "- Compare dynamic-shape runs by throughput and stage means; do not assume larger input size is the only cause without matching configs and engine profile details.",
    ]


def preload_notes(rows: list[dict[str, Any]]) -> list[str]:
    matched = [row for row in rows if "preload" in str(row.get("run_name", "")).lower() or "preload" in str(row.get("_summary_path", "")).lower()]
    if not matched:
        return ["- No preload run was detected."]
    return [
        "- At least one preload run was detected.",
        "- Use preload runs to isolate model/runtime stages from image loading; compare `image_load_mean_ms` before drawing inference-runtime conclusions.",
    ]


def sync_async_notes(rows: list[dict[str, Any]]) -> list[str]:
    has_sync = any(row.get("mode") == "benchmark" for row in rows)
    has_async = any(row.get("mode") == "async_benchmark" for row in rows)
    notes = [
        "- AsyncRunner measures image-sequence pipeline throughput, not request-level service latency.",
    ]
    if has_sync and has_async:
        notes.append("- Sync rows describe per-image closed-loop benchmark latency; async rows describe pipeline wall-clock throughput over an image sequence.")
        notes.append("- Compare async `throughput_fps` against sync `fps`, but do not treat async `total_stage_mean_ms` as request-level latency.")
    elif has_async:
        notes.append("- This matrix contains async runs only; service request latency still requires a future service/client measurement path.")
    else:
        notes.append("- This matrix contains sync runs only; no pipeline throughput comparison is available.")
    return notes


def write_report(path: Path, matrix_name: str, rows: list[dict[str, Any]], warnings: list[str], artifacts: dict[str, str]) -> None:
    lines = [
        f"# Benchmark Matrix Report: {matrix_name}",
        "",
        "## Matrix Overview",
        "",
        f"- Matrix name: `{matrix_name}`",
        f"- Runs included: {len(rows)}",
        f"- Generated at: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Runs Included",
        "",
        "| run | mode | backend | model | summary |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['run_name']} | {format_cell(row['mode'])} | {format_cell(row['backend'])} | "
            f"{format_cell(row['model_name'])} | {row['_summary_path']} |"
        )

    lines.extend([
        "",
        "## Summary Table",
        "",
        "| run | mode | images | failed | fps/throughput | total mean ms | total p95 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['run_name']} | {format_cell(row['mode'])} | {format_cell(row['processed_images'])} | "
            f"{format_cell(row['failed_images'])} | {format_cell(row['throughput_fps'])} | "
            f"{format_cell(row['total_mean_ms'])} | {format_cell(row['total_p95_ms'])} |"
        )

    lines.extend([
        "",
        "## Latency Comparison",
        "",
        "| run | image load mean | preprocess mean | inference mean | postprocess mean |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['run_name']} | {format_cell(row['image_load_mean_ms'])} | "
            f"{format_cell(row['preprocess_mean_ms'])} | {format_cell(row['inference_mean_ms'])} | "
            f"{format_cell(row['postprocess_mean_ms'])} |"
        )

    lines.extend(["", "## Sync vs Async Notes", ""])
    lines.extend(sync_async_notes(rows))
    lines.extend(["", "## Dynamic Shape Notes", ""])
    lines.extend(dynamic_shape_notes(rows))
    lines.extend(["", "## Preload Notes", ""])
    lines.extend(preload_notes(rows))
    lines.extend(["", "## Bottleneck Analysis", ""])
    lines.extend(bottleneck_notes(rows))

    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)

    lines.extend([
        "",
        "## Artifacts",
        "",
        "| artifact | path |",
        "| --- | --- |",
    ])
    for name, artifact_path in artifacts.items():
        lines.append(f"| {name} | {artifact_path} |")

    path.write_text("\n".join(lines) + "\n")


def write_matrix_summary(path: Path, matrix_name: str, rows: list[dict[str, Any]], warnings: list[str], artifacts: dict[str, str]) -> None:
    payload = {
        "mode": "benchmark_matrix",
        "matrix_name": matrix_name,
        "run_count": len(rows),
        "warnings": warnings,
        "artifacts": artifacts,
        "runs": [
            {key: row.get(key, "") for key in COMPARISON_FIELDS}
            | {"summary": row.get("_summary_path", "")}
            for row in rows
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    args = parse_args()
    warnings: list[str] = []

    if args.config:
        config_path = Path(args.config)
        try:
            matrix_name, runs, config_warnings = parse_matrix_config(config_path)
            warnings.extend(config_warnings)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    else:
        config_path = None
        matrix_name = args.matrix_name
        entries = args.summary + args.summaries
        runs = [parse_summary_entry(entry) for entry in entries]

    if not runs:
        print("error: no benchmark summaries were provided", file=sys.stderr)
        return 1

    output_root = Path(args.output_root)
    run_dir = output_root / f"{timestamp()}_benchmark_matrix_{sanitize_run_name(matrix_name)}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{timestamp()}_benchmark_matrix_{sanitize_run_name(matrix_name)}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)

    matrix_config_path = run_dir / "matrix_config.yaml"
    matrix_summary_path = run_dir / "matrix_summary.json"
    comparison_csv_path = run_dir / "comparison.csv"
    report_md_path = run_dir / "report.md"

    if config_path:
        shutil.copyfile(config_path, matrix_config_path)
    else:
        lines = [f"matrix_name: {matrix_name}", "runs:"]
        for run in runs:
            lines.extend([f"  - name: {run['name']}", f"    summary: {run['summary']}"])
        matrix_config_path.write_text("\n".join(lines) + "\n")

    rows: list[dict[str, Any]] = []
    for run in runs:
        summary_path = Path(run["summary"])
        payload, error = load_json(summary_path)
        if error:
            warnings.append(f"{run['name']}: {error}")
            continue
        assert payload is not None
        row, row_warnings = row_from_summary(run["name"], summary_path, payload)
        rows.append(row)
        warnings.extend(row_warnings)

    if not rows:
        print("error: no valid benchmark summaries were loaded", file=sys.stderr)
        return 1

    write_comparison_csv(comparison_csv_path, rows)

    artifacts = {
        "matrix_config": str(matrix_config_path),
        "matrix_summary": str(matrix_summary_path),
        "comparison_csv": str(comparison_csv_path),
        "report": str(report_md_path),
    }
    write_matrix_summary(matrix_summary_path, matrix_name, rows, warnings, artifacts)
    write_report(report_md_path, matrix_name, rows, warnings, artifacts)

    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)

    print("EdgeVision Benchmark Matrix")
    print(f"  matrix: {matrix_name}")
    print(f"  runs: {len(rows)}")
    print(f"  run_dir: {run_dir}")
    print(f"  report: {report_md_path}")
    print(f"  comparison_csv: {comparison_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
