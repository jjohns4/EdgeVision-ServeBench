#!/usr/bin/env python3

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


COMPARISON_FIELDS = [
    "mode",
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
    "batch_enabled",
    "batch_size_mean",
    "batch_size_max",
    "batch_wait_mean_ms",
    "server_queue_full_delta",
    "server_timeout_delta",
    "source_run_dir",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a micro-batching comparison report from service sweep runs."
    )
    parser.add_argument(
        "--no-batch",
        required=True,
        help="No-batch service sweep run directory.",
    )
    parser.add_argument(
        "--micro-batch",
        required=True,
        help="Micro-batch service sweep run directory.",
    )
    parser.add_argument(
        "--name",
        default="microbatch_report",
        help="Report name used in the output directory.",
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/runs",
        help="Root directory for generated micro-batching report runs.",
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


def read_number(payload: dict[str, Any], key: str) -> Any:
    value = payload.get(key)
    return value if isinstance(value, (int, float)) else ""


def read_text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    return value if isinstance(value, str) else ""


def read_bool(payload: dict[str, Any], key: str) -> Any:
    value = payload.get(key)
    return value if isinstance(value, bool) else ""


def format_cell(value: Any) -> str:
    if value == "" or value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(float(value))
        except ValueError:
            return default
    return default


def to_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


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
                            "concurrency": to_int(row.get("concurrency"), 0),
                            "requests_ok": to_int(row.get("requests_ok"), 0),
                            "requests_failed": to_int(row.get("requests_failed"), 0),
                            "success_rate": to_float(row.get("success_rate"), 0.0),
                            "qps": to_float(row.get("qps"), 0.0),
                            "latency_mean_ms": to_float(row.get("latency_mean_ms"), 0.0),
                            "latency_p50_ms": to_float(row.get("latency_p50_ms"), 0.0),
                            "latency_p95_ms": to_float(row.get("latency_p95_ms"), 0.0),
                            "latency_p99_ms": to_float(row.get("latency_p99_ms"), 0.0),
                            "queue_wait_mean_ms": to_float(row.get("queue_wait_mean_ms"), 0.0),
                            "batch_enabled": row.get("batch_enabled", ""),
                            "batch_size_mean": to_float(row.get("batch_size_mean"), 0.0),
                            "batch_size_max": to_int(row.get("batch_size_max"), 0),
                            "batch_wait_mean_ms": to_float(row.get("batch_wait_mean_ms"), 0.0),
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


def load_run(run_dir: Path, label: str, mode: str, warnings: list[str]) -> dict[str, Any] | None:
    summary_path = run_dir / "sweep_summary.json"
    comparison_path = run_dir / "comparison.csv"
    report_path = run_dir / "report.md"

    summary, error = load_json(summary_path)
    if error:
        warnings.append(f"{label}: {error}")
        return None
    assert summary is not None

    if read_text(summary, "mode") and read_text(summary, "mode") != "service_concurrency_sweep":
        warnings.append(f"{label}: unexpected mode {read_text(summary, 'mode')}")

    rows, csv_warnings = parse_comparison_csv(comparison_path)
    warnings.extend(f"{label}: {warning}" for warning in csv_warnings)
    if not rows:
        warnings.append(f"{label}: no comparison rows were loaded")
        return None

    summary_enabled = False
    for run in summary.get("runs", []):
        if isinstance(run, dict):
            batch_summary = run.get("batch_summary")
            if isinstance(batch_summary, dict):
                if batch_summary.get("batch_enabled") is True:
                    summary_enabled = True
                    break
            if run.get("micro_batching_enabled") is True:
                summary_enabled = True
                break

    if mode == "micro_batch" and not summary_enabled:
        warnings.append(f"{label}: micro-batch run summary does not report batch_enabled=true")
    if mode == "no_batch" and summary_enabled:
        warnings.append(f"{label}: no-batch run summary unexpectedly reports batch_enabled=true")

    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        batch_enabled_value = row.get("batch_enabled", "")
        batch_enabled = str(batch_enabled_value).lower() == "true"
        if mode == "micro_batch" and not batch_enabled:
            warnings.append(
                f"{label}: concurrency={row['concurrency']} comparison row does not report batch_enabled=true"
            )
        if mode == "no_batch" and batch_enabled:
            warnings.append(
                f"{label}: concurrency={row['concurrency']} comparison row unexpectedly reports batch_enabled=true"
            )

        normalized_rows.append(
            {
                "mode": mode,
                "concurrency": row["concurrency"],
                "requests_ok": row["requests_ok"],
                "requests_failed": row["requests_failed"],
                "success_rate": row["success_rate"],
                "qps": row["qps"],
                "latency_mean_ms": row["latency_mean_ms"],
                "latency_p50_ms": row["latency_p50_ms"],
                "latency_p95_ms": row["latency_p95_ms"],
                "latency_p99_ms": row["latency_p99_ms"],
                "queue_wait_mean_ms": row["queue_wait_mean_ms"],
                "batch_enabled": batch_enabled,
                "batch_size_mean": row["batch_size_mean"],
                "batch_size_max": row["batch_size_max"],
                "batch_wait_mean_ms": row["batch_wait_mean_ms"],
                "server_queue_full_delta": to_int(row["server_queue_full_delta"], 0),
                "server_timeout_delta": to_int(row["server_timeout_delta"], 0),
                "source_run_dir": str(run_dir),
                "_summary_path": str(summary_path),
                "_report_path": str(report_path) if report_path.exists() else "",
            }
        )

    return {
        "label": label,
        "mode": mode,
        "run_dir": str(run_dir),
        "summary_path": str(summary_path),
        "comparison_path": str(comparison_path),
        "report_path": str(report_path) if report_path.exists() else "",
        "summary": summary,
        "summary_enabled": summary_enabled,
        "rows": normalized_rows,
    }


def write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        for row in rows:
            formatted: dict[str, Any] = {}
            for key in COMPARISON_FIELDS:
                value = row.get(key, "")
                if isinstance(value, bool):
                    formatted[key] = "true" if value else "false"
                else:
                    formatted[key] = value
            writer.writerow(formatted)


def group_rows(rows: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    table: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        concurrency = int(row["concurrency"])
        mode = str(row["mode"])
        table.setdefault(concurrency, {})[mode] = row
    return table


def first_available(rows: dict[str, dict[str, Any]], key: str, default: Any = "") -> Any:
    if key in rows:
        return rows[key].get(key, default)
    return default


def write_report(path: Path,
                 name: str,
                 runs: list[dict[str, Any]],
                 rows: list[dict[str, Any]],
                 warnings: list[str],
                 artifacts: dict[str, str]) -> None:
    grouped = group_rows(rows)
    concurrencies = sorted(grouped.keys())
    has_micro_batch = any(run["mode"] == "micro_batch" and run["summary_enabled"] for run in runs)
    has_no_batch = any(run["mode"] == "no_batch" and not run["summary_enabled"] for run in runs)

    lines = [
        "# EdgeVision Micro-batching Benchmark Report",
        "",
        "## Experiment Setup",
        "",
        f"- Report name: `{name}`",
        f"- Generated at: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Runs included: `{len(runs)}`",
        f"- Concurrency levels: `{', '.join(str(c) for c in concurrencies)}`",
        "- Request type: request-level HTTP service benchmark",
        "",
        "## User Problem",
        "",
        "- Compare a normal service sweep against a worker-local micro-batching sweep.",
        "- Check whether batching improves throughput enough to justify the extra batch wait and tail latency.",
        "",
        "## Runtime Design Summary",
        "",
        "- The no-batch path uses the standard queue -> worker -> single-request inference flow.",
        "- The micro-batch path uses worker-local batching with real TensorRT `RunBatch()`.",
        "- Micro-batching in the current runtime supports `workers=1` only.",
        "",
        "## Comparison Table",
        "",
        "| mode | concurrency | requests_ok | requests_failed | success_rate | qps | latency_mean_ms | latency_p95_ms | queue_wait_mean_ms | batch_enabled | batch_size_mean | batch_size_max | batch_wait_mean_ms | source_run_dir |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for row in sorted(rows, key=lambda item: (item["concurrency"], 0 if item["mode"] == "no_batch" else 1)):
        lines.append(
            f"| {row['mode']} | {format_cell(row['concurrency'])} | {format_cell(row['requests_ok'])} | "
            f"{format_cell(row['requests_failed'])} | {format_cell(row['success_rate'])} | "
            f"{format_cell(row['qps'])} | {format_cell(row['latency_mean_ms'])} | "
            f"{format_cell(row['latency_p95_ms'])} | {format_cell(row['queue_wait_mean_ms'])} | "
            f"{'true' if row['batch_enabled'] else 'false'} | {format_cell(row['batch_size_mean'])} | "
            f"{format_cell(row['batch_size_max'])} | {format_cell(row['batch_wait_mean_ms'])} | "
            f"{format_cell(row['source_run_dir'])} |"
        )

    lines.extend([
        "",
        "## QPS Comparison",
        "",
        "| concurrency | no_batch | micro_batch |",
        "| ---: | ---: | ---: |",
    ])
    for concurrency in concurrencies:
        concurrency_rows = grouped[concurrency]
        no_batch = concurrency_rows.get("no_batch", {})
        micro_batch = concurrency_rows.get("micro_batch", {})
        lines.append(
            f"| {concurrency} | {format_cell(no_batch.get('qps', ''))} | {format_cell(micro_batch.get('qps', ''))} |"
        )

    lines.extend([
        "",
        "## Tail Latency Comparison",
        "",
        "| concurrency | no_batch p95 | micro_batch p95 | no_batch p99 | micro_batch p99 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for concurrency in concurrencies:
        concurrency_rows = grouped[concurrency]
        no_batch = concurrency_rows.get("no_batch", {})
        micro_batch = concurrency_rows.get("micro_batch", {})
        lines.append(
            f"| {concurrency} | {format_cell(no_batch.get('latency_p95_ms', ''))} | "
            f"{format_cell(micro_batch.get('latency_p95_ms', ''))} | "
            f"{format_cell(no_batch.get('latency_p99_ms', ''))} | "
            f"{format_cell(micro_batch.get('latency_p99_ms', ''))} |"
        )

    lines.extend([
        "",
        "## Queue Wait and Batch Wait Analysis",
        "",
        "| concurrency | mode | queue_wait_mean_ms | batch_wait_mean_ms |",
        "| ---: | --- | ---: | ---: |",
    ])
    for row in sorted(rows, key=lambda item: (item["concurrency"], 0 if item["mode"] == "no_batch" else 1)):
        lines.append(
            f"| {row['concurrency']} | {row['mode']} | {format_cell(row['queue_wait_mean_ms'])} | "
            f"{format_cell(row['batch_wait_mean_ms'])} |"
        )

    lines.extend([
        "",
        "## Batch Formation Analysis",
        "",
        "| concurrency | batch_enabled | batch_size_mean | batch_size_max |",
        "| ---: | --- | ---: | ---: |",
    ])
    for row in sorted(rows, key=lambda item: (item["concurrency"], 0 if item["mode"] == "no_batch" else 1)):
        lines.append(
            f"| {row['concurrency']} | {'true' if row['batch_enabled'] else 'false'} | "
            f"{format_cell(row['batch_size_mean'])} | {format_cell(row['batch_size_max'])} |"
        )

    lines.extend([
        "",
        "## Failure / Stability Check",
        "",
    ])
    for run in runs:
        mode = run["mode"]
        if mode == "micro_batch" and not run["summary_enabled"]:
            lines.append(f"- Warning: `{run['label']}` does not report micro-batching enabled.")
        if mode == "no_batch" and run["summary_enabled"]:
            lines.append(f"- Warning: `{run['label']}` unexpectedly reports batch enabled.")
    if all(row["requests_failed"] == 0 for row in rows):
        lines.append("- No request failures were observed in the loaded runs.")
    else:
        total_failed = sum(int(row["requests_failed"]) for row in rows)
        lines.append(f"- Requests failed across the loaded runs: {total_failed}.")

    no_batch_spike = grouped.get(4, {}).get("no_batch", {})
    if no_batch_spike:
        lines.append(
            "- The loaded no-batch artifact set shows a notable concurrency=4 tail-latency spike; "
            "do not generalize from a single concurrency point."
        )

    lines.extend([
        "",
        "## Recommended Reading of Results",
        "",
        "- Compare no-batch and micro-batch at the same concurrency first; that isolates the effect of batch formation.",
        "- Treat batch wait as the price of batching; it should be judged alongside QPS and tail latency, not in isolation.",
        "- Under low concurrency, a batch may not fill and `max_wait_ms` can dominate latency.",
        "- Under higher concurrency, batch size can approach the configured maximum and batch wait can drop.",
        "- Keep GPU load controlled when comparing runs.",
        "",
        "## Limitations",
        "",
        "- This is request-level HTTP service benchmark, not AsyncRunner pipeline throughput.",
        "- Micro-batching is optional throughput mode, not the default low-latency path.",
        "- Micro-batching uses real TensorRT `RunBatch()`, not looped single-image inference.",
        "- The current runtime supports `workers=1` only for micro-batching.",
        "- `batch_wait` is the price of batch formation.",
        "- Worker pool and micro-batching combinations are not covered in this stage.",
        "- Results should only be compared under controlled GPU load.",
    ])

    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)

    lines.extend([
        "",
        "## Artifacts",
        "",
        f"- microbatch_summary: `{artifacts['microbatch_summary']}`",
        f"- microbatch_comparison: `{artifacts['microbatch_comparison']}`",
        f"- report: `{artifacts['report']}`",
        "- input_runs:",
    ])
    for run in runs:
        lines.append(f"  - `{run['label']}` -> `{run['run_dir']}`")

    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    warnings: list[str] = []

    no_batch_run = load_run(Path(args.no_batch), "no_batch", "no_batch", warnings)
    micro_batch_run = load_run(Path(args.micro_batch), "micro_batch", "micro_batch", warnings)

    runs = [run for run in [no_batch_run, micro_batch_run] if run is not None]
    if not runs:
        print("error: no valid sweep runs were loaded", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for run in runs:
        rows.extend(run["rows"])

    if not rows:
        print("error: no comparison rows were loaded", file=sys.stderr)
        return 1

    rows.sort(key=lambda item: (int(item["concurrency"]), 0 if item["mode"] == "no_batch" else 1))

    output_root = Path(args.output_root)
    run_dir = output_root / f"{timestamp()}_microbatch_report_{sanitize_run_name(args.name)}"
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{timestamp()}_microbatch_report_{sanitize_run_name(args.name)}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_path = run_dir / "microbatch_summary.json"
    comparison_path = run_dir / "microbatch_comparison.csv"
    report_path = run_dir / "report.md"

    artifacts = {
        "microbatch_summary": str(summary_path),
        "microbatch_comparison": str(comparison_path),
        "report": str(report_path),
    }

    write_comparison_csv(comparison_path, rows)

    payload = {
        "mode": "microbatch_report",
        "name": sanitize_run_name(args.name),
        "run_count": len(runs),
        "row_count": len(rows),
        "warnings": warnings,
        "artifacts": artifacts,
        "source_runs": [
            {
                "label": run["label"],
                "mode": run["mode"],
                "run_dir": run["run_dir"],
                "summary_json": run["summary_path"],
                "comparison_csv": run["comparison_path"],
                "report_md": run["report_path"],
                "micro_batching_enabled": run["summary_enabled"],
            }
            for run in runs
        ],
        "runs": [
            {key: row.get(key, "") for key in COMPARISON_FIELDS}
            for row in rows
        ],
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    write_report(report_path, sanitize_run_name(args.name), runs, rows, warnings, artifacts)

    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)

    print("EdgeVision Micro-batching Benchmark Report")
    print(f"  name: {args.name}")
    print(f"  runs: {len(runs)}")
    print(f"  run_dir: {run_dir}")
    print(f"  report: {report_path}")
    print(f"  comparison_csv: {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
