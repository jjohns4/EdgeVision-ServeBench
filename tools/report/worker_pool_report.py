#!/usr/bin/env python3

import argparse
import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


COMPARISON_FIELDS = [
    "workers",
    "concurrency",
    "requests_ok",
    "requests_failed",
    "success_rate",
    "qps",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "queue_wait_mean_ms",
    "preprocess_mean_ms",
    "inference_mean_ms",
    "postprocess_mean_ms",
    "server_queue_full_delta",
    "server_timeout_delta",
    "source_run_dir",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a worker-pool experiment report from service sweep runs."
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        required=True,
        help="Input run as label=run_dir. Label should include the worker count, e.g. workers1=... .",
    )
    parser.add_argument(
        "--name",
        default="worker_pool_report",
        help="Worker-pool report name used in the output directory.",
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/runs",
        help="Root directory for generated worker-pool report runs.",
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


def parse_run_entry(entry: str) -> dict[str, str]:
    if "=" in entry:
        label, path = entry.split("=", 1)
        label = label.strip()
        path = path.strip()
    else:
        path = entry.strip()
        label = Path(path).name

    if not label:
        raise ValueError(f"invalid run entry: {entry}")

    worker_match = re.search(r"(\d+)", label)
    if worker_match is None:
        raise ValueError(
            f"run label must encode the worker count, e.g. workers1=..., got {label!r}"
        )

    return {
        "label": label,
        "workers": worker_match.group(1),
        "run_dir": path,
    }


def read_number(payload: dict[str, Any], key: str) -> Any:
    value = payload.get(key)
    return value if isinstance(value, (int, float)) else ""


def read_text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    return value if isinstance(value, str) else ""


def format_cell(value: Any) -> str:
    if value == "" or value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def parse_comparison_csv(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []

    try:
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                return [], [f"{path} has no header"]
            for index, row in enumerate(reader, start=1):
                try:
                    rows.append(
                        {
                            "concurrency": int(float(row.get("concurrency", "0"))),
                            "requests_ok": int(float(row.get("requests_ok", "0"))),
                            "requests_failed": int(float(row.get("requests_failed", "0"))),
                            "success_rate": float(row.get("success_rate", "0") or 0.0),
                            "qps": float(row.get("qps", "0") or 0.0),
                            "latency_mean_ms": float(row.get("latency_mean_ms", "0") or 0.0),
                            "latency_p50_ms": float(row.get("latency_p50_ms", "0") or 0.0),
                            "latency_p95_ms": float(row.get("latency_p95_ms", "0") or 0.0),
                            "latency_p99_ms": float(row.get("latency_p99_ms", "0") or 0.0),
                            "queue_wait_mean_ms": float(row.get("queue_wait_mean_ms", "0") or 0.0),
                            "preprocess_mean_ms": float(row.get("preprocess_mean_ms", "0") or 0.0),
                            "inference_mean_ms": float(row.get("inference_mean_ms", "0") or 0.0),
                            "postprocess_mean_ms": float(row.get("postprocess_mean_ms", "0") or 0.0),
                            "server_queue_full_delta": row.get("server_queue_full_delta", ""),
                            "server_timeout_delta": row.get("server_timeout_delta", ""),
                            "source_run_dir": row.get("source_run_dir", ""),
                        }
                    )
                except ValueError as exc:
                    warnings.append(f"{path}: row {index} could not be parsed: {exc}")
    except OSError as exc:
        warnings.append(f"failed to read {path}: {exc}")
    return rows, warnings


def build_report_rows(
    runs: list[dict[str, str]],
    warnings: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source_runs: list[dict[str, Any]] = []
    experiment_context: dict[str, Any] = {}

    for run in runs:
        run_dir = Path(run["run_dir"])
        summary_path = run_dir / "sweep_summary.json"
        comparison_path = run_dir / "comparison.csv"
        report_path = run_dir / "report.md"

        summary, error = load_json(summary_path)
        if error:
            warnings.append(f"{run['label']}: {error}")
            continue
        assert summary is not None

        if not experiment_context:
            experiment_context = {
                "infer_url": read_text(summary, "infer_url"),
                "metrics_url": read_text(summary, "metrics_url"),
                "image_path": read_text(summary, "image_path"),
                "total_requests": read_number(summary, "total_requests"),
                "warmup_requests": read_number(summary, "warmup_requests"),
                "client_timeout_ms": read_number(summary, "client_timeout_ms"),
            }

        if read_text(summary, "mode") and read_text(summary, "mode") != "service_concurrency_sweep":
            warnings.append(f"{run['label']}: unexpected mode {read_text(summary, 'mode')}")

        comparison_rows, comparison_warnings = parse_comparison_csv(comparison_path)
        warnings.extend(f"{run['label']}: {warning}" for warning in comparison_warnings)
        if not comparison_rows:
            warnings.append(f"{run['label']}: no comparison rows were loaded")
            continue

        source_runs.append(
            {
                "label": run["label"],
                "workers": int(run["workers"]),
                "run_dir": str(run_dir),
                "summary_json": str(summary_path),
                "comparison_csv": str(comparison_path),
                "report_md": str(report_path) if report_path.exists() else "",
                "summary": summary,
            }
        )

        for row in comparison_rows:
            row["workers"] = int(run["workers"])
            row["source_run_dir"] = str(run_dir)
            rows.append(row)

    rows.sort(key=lambda row: (int(row["workers"]), int(row["concurrency"])))
    source_runs.sort(key=lambda item: item["workers"])
    return rows, {"source_runs": source_runs, "experiment_context": experiment_context}


def write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in COMPARISON_FIELDS})


def write_summary_json(
    path: Path,
    name: str,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    artifacts: dict[str, Any],
    warnings: list[str],
) -> None:
    payload = {
        "mode": "worker_pool_report",
        "name": name,
        "run_count": len(metadata.get("source_runs", [])),
        "row_count": len(rows),
        "warnings": warnings,
        "experiment_context": metadata.get("experiment_context", {}),
        "source_runs": [
            {
                "label": item["label"],
                "workers": item["workers"],
                "run_dir": item["run_dir"],
                "summary_json": item["summary_json"],
                "comparison_csv": item["comparison_csv"],
                "report_md": item["report_md"],
            }
            for item in metadata.get("source_runs", [])
        ],
        "artifacts": artifacts,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def format_ratio(numerator: float, denominator: float) -> str:
    if denominator == 0:
        return "N/A"
    return f"{(numerator / denominator):.2f}x"


def worker_qps_by_concurrency(rows: list[dict[str, Any]]) -> dict[int, dict[int, float]]:
    table: dict[int, dict[int, float]] = {}
    for row in rows:
        workers = int(row["workers"])
        concurrency = int(row["concurrency"])
        table.setdefault(concurrency, {})[workers] = float(row["qps"])
    return table


def worker_latency_by_concurrency(rows: list[dict[str, Any]], key: str) -> dict[int, dict[int, float]]:
    table: dict[int, dict[int, float]] = {}
    for row in rows:
        workers = int(row["workers"])
        concurrency = int(row["concurrency"])
        table.setdefault(concurrency, {})[workers] = float(row[key])
    return table


def summarize_failures(rows: list[dict[str, Any]]) -> list[str]:
    notes = []
    if not rows:
        return ["- No rows were loaded."]
    total_failed = sum(int(row["requests_failed"]) for row in rows)
    total_ok = sum(int(row["requests_ok"]) for row in rows)
    if total_failed == 0:
        notes.append("- No request failures were observed in the loaded runs.")
    else:
        notes.append(f"- Requests failed across the loaded runs: {total_failed}.")
    notes.append(f"- Successful requests across the loaded runs: {total_ok}.")

    queue_full = [row for row in rows if row.get("server_queue_full_delta") not in ("", "0", 0)]
    timeout = [row for row in rows if row.get("server_timeout_delta") not in ("", "0", 0)]
    if queue_full:
        notes.append("- At least one run recorded queue_full deltas.")
    if timeout:
        notes.append("- At least one run recorded timeout deltas.")
    if not queue_full and not timeout:
        notes.append("- No queue_full or timeout deltas were reported in the loaded runs.")
    return notes


def write_report(
    path: Path,
    name: str,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    artifacts: dict[str, Any],
    warnings: list[str],
) -> None:
    source_runs = metadata.get("source_runs", [])
    context = metadata.get("experiment_context", {})
    qps_table = worker_qps_by_concurrency(rows)
    p95_table = worker_latency_by_concurrency(rows, "latency_p95_ms")
    queue_wait_table = worker_latency_by_concurrency(rows, "queue_wait_mean_ms")

    lines = [
        "# EdgeVision Worker Pool Experiment Report",
        "",
        "## Experiment Setup",
        "",
        f"- Report name: `{name}`",
        f"- Generated at: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Runs included: `{len(source_runs)}`",
        f"- Concurrency levels: `{', '.join(str(c) for c in sorted(qps_table.keys()))}`",
        f"- Request type: request-level HTTP service benchmark",
        "",
        "## User Problem",
        "",
        "- Measure whether adding independent service workers reduces queue wait and tail latency under concurrency.",
        "- Check whether worker pool changes improve throughput without increasing failure rate.",
        "",
        "## Worker Ownership Design",
        "",
        "- Each worker owns an independent `SyncRunner` and TensorRT backend instance.",
        "- Workers do not share TensorRT execution context, CUDA stream, or device buffers.",
        "- The bounded request queue and metrics object are shared.",
        "",
        "## Summary Table",
        "",
        "| workers | concurrency | requests_ok | requests_failed | success_rate | qps | latency_p95_ms | queue_wait_mean_ms | source_run_dir |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {format_cell(row['workers'])} | {format_cell(row['concurrency'])} | "
            f"{format_cell(row['requests_ok'])} | {format_cell(row['requests_failed'])} | "
            f"{format_cell(row['success_rate'])} | {format_cell(row['qps'])} | "
            f"{format_cell(row['latency_p95_ms'])} | {format_cell(row['queue_wait_mean_ms'])} | "
            f"{format_cell(row['source_run_dir'])} |"
        )

    lines.extend([
        "",
        "## QPS Comparison",
        "",
        "QPS by concurrency and worker count.",
        "",
        "| concurrency | " + " | ".join(f"workers {workers}" for workers in sorted({row['workers'] for row in rows})) + " |",
        "| ---: | " + " | ".join("---:" for _ in sorted({row['workers'] for row in rows})) + " |",
    ])
    for concurrency in sorted(qps_table.keys()):
        cells = [f"{concurrency}"]
        for workers in sorted({row["workers"] for row in rows}):
            value = qps_table.get(concurrency, {}).get(workers, "")
            cells.append(format_cell(value))
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## Tail Latency Comparison",
        "",
        "P95 latency by concurrency and worker count.",
        "",
        "| concurrency | " + " | ".join(f"workers {workers}" for workers in sorted({row['workers'] for row in rows})) + " |",
        "| ---: | " + " | ".join("---:" for _ in sorted({row['workers'] for row in rows})) + " |",
    ])
    for concurrency in sorted(p95_table.keys()):
        cells = [f"{concurrency}"]
        for workers in sorted({row["workers"] for row in rows}):
            value = p95_table.get(concurrency, {}).get(workers, "")
            cells.append(format_cell(value))
        lines.append("| " + " | ".join(cells) + " |")

    p99_table = worker_latency_by_concurrency(rows, "latency_p99_ms")
    lines.extend([
        "",
        "P99 latency by concurrency and worker count.",
        "",
        "| concurrency | " + " | ".join(f"workers {workers}" for workers in sorted({row['workers'] for row in rows})) + " |",
        "| ---: | " + " | ".join("---:" for _ in sorted({row['workers'] for row in rows})) + " |",
    ])
    for concurrency in sorted(p99_table.keys()):
        cells = [f"{concurrency}"]
        for workers in sorted({row["workers"] for row in rows}):
            value = p99_table.get(concurrency, {}).get(workers, "")
            cells.append(format_cell(value))
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## Queue Wait Analysis",
        "",
        "Mean queue wait by concurrency and worker count.",
        "",
        "| concurrency | " + " | ".join(f"workers {workers}" for workers in sorted({row['workers'] for row in rows})) + " |",
        "| ---: | " + " | ".join("---:" for _ in sorted({row['workers'] for row in rows})) + " |",
    ])
    for concurrency in sorted(queue_wait_table.keys()):
        cells = [f"{concurrency}"]
        for workers in sorted({row["workers"] for row in rows}):
            value = queue_wait_table.get(concurrency, {}).get(workers, "")
            cells.append(format_cell(value))
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## Failure / Stability Check",
        "",
    ])
    lines.extend(summarize_failures(rows))

    lines.extend([
        "",
        "## Recommended Reading of Results",
        "",
        "- Compare rows at the same concurrency first; that isolates the worker-count effect from client load.",
        "- Look at queue wait and tail latency together; lower queue wait is only useful if P95/P99 stay controlled.",
        "- Treat QPS gains as useful only when request success rate remains stable.",
        "- `worker_id` distribution in per-run `latency.csv` can help confirm actual worker usage if needed.",
        "",
        "## Limitations",
        "",
        "- This is request-level HTTP service benchmark, not AsyncRunner pipeline throughput.",
        "- `workers>1` uses independent `SyncRunner` / TensorRT context / CUDA stream / device buffers per worker.",
        "- Worker pool may reduce queue wait under high concurrency, but does not guarantee linear QPS scaling.",
        "- `workers=4` can introduce GPU scheduling or resource contention; always check tail latency.",
        "- Results should only be compared under controlled GPU load.",
    ])

    if context:
        lines.extend([
            "",
            "## Experiment Context",
            "",
            f"- infer_url: `{format_cell(context.get('infer_url', ''))}`",
            f"- metrics_url: `{format_cell(context.get('metrics_url', ''))}`",
            f"- image_path: `{format_cell(context.get('image_path', ''))}`",
            f"- total_requests: `{format_cell(context.get('total_requests', ''))}`",
            f"- warmup_requests: `{format_cell(context.get('warmup_requests', ''))}`",
            f"- client_timeout_ms: `{format_cell(context.get('client_timeout_ms', ''))}`",
        ])

    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)

    lines.extend([
        "",
        "## Artifacts",
        "",
        f"- worker_pool_summary: `{artifacts['worker_pool_summary']}`",
        f"- worker_pool_comparison: `{artifacts['worker_pool_comparison']}`",
        f"- report: `{artifacts['report']}`",
        "- input_runs:",
    ])
    for item in source_runs:
        lines.append(f"  - `{item['label']}` -> `{item['run_dir']}`")

    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    warnings: list[str] = []

    try:
        runs = [parse_run_entry(entry) for entry in args.run]
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not runs:
        print("error: no runs were provided", file=sys.stderr)
        return 1

    output_root = Path(args.output_root)
    run_dir = output_root / f"{timestamp()}_worker_pool_report_{sanitize_run_name(args.name)}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{timestamp()}_worker_pool_report_{sanitize_run_name(args.name)}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_path = run_dir / "worker_pool_summary.json"
    comparison_path = run_dir / "worker_pool_comparison.csv"
    report_path = run_dir / "report.md"

    rows, metadata = build_report_rows(runs, warnings)
    if not rows:
        print("error: no valid worker-pool comparison rows were loaded", file=sys.stderr)
        return 1

    artifacts = {
        "worker_pool_summary": str(summary_path),
        "worker_pool_comparison": str(comparison_path),
        "report": str(report_path),
        "input_runs": [item["run_dir"] for item in metadata.get("source_runs", [])],
    }

    write_comparison_csv(comparison_path, rows)
    write_summary_json(summary_path, args.name, rows, metadata, artifacts, warnings)
    write_report(report_path, args.name, rows, metadata, artifacts, warnings)

    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)

    print("EdgeVision Worker Pool Experiment Report")
    print(f"  name: {args.name}")
    print(f"  run_dir: {run_dir}")
    print(f"  report: {report_path}")
    print(f"  comparison_csv: {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
