from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = Path("reports/sgfr-bwt-analysis/cifar100_bwt_margin_source_summary.md")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_runs(path: Path) -> list[dict[str, Any]]:
    obj = load_json(path)
    if isinstance(obj, dict) and isinstance(obj.get("all_results"), list):
        return [run for run in obj["all_results"] if isinstance(run, dict)]
    if isinstance(obj, dict):
        return [obj]
    raise ValueError(f"cannot load runs from {path}")


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def pstdev(values: list[float]) -> float | None:
    return statistics.pstdev(values) if len(values) > 1 else 0.0 if values else None


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}"


def task_keys(run: dict[str, Any]) -> list[str]:
    names = run.get("task_names")
    if isinstance(names, list) and names:
        return [str(name) for name in names]
    gains = run.get("calibrated_diagonal_gain")
    if isinstance(gains, dict):
        return sorted(str(key) for key in gains)
    return []


def old_task_keys(run: dict[str, Any]) -> list[str]:
    keys = task_keys(run)
    return keys[:-1]


def metric_values(runs: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for run in runs:
        value = as_float(run.get(key))
        if value is not None:
            values.append(value)
    return values


def dict_mean(run: dict[str, Any], key: str, tasks: list[str]) -> float | None:
    raw = run.get(key)
    if not isinstance(raw, dict):
        return None
    values = []
    for task in tasks:
        value = as_float(raw.get(task))
        if value is not None:
            values.append(value)
    return mean(values)


def diagonal_mean(run: dict[str, Any], task_count: int) -> float | None:
    matrix = run.get("R_matrix")
    if not isinstance(matrix, list):
        return None
    values = []
    for index in range(task_count):
        if index < len(matrix) and isinstance(matrix[index], list) and index < len(matrix[index]):
            value = as_float(matrix[index][index])
            if value is not None:
                values.append(value)
    return mean(values)


def source_field_mean(
    run: dict[str, Any],
    block_key: str,
    tasks: list[str],
    field: str,
) -> float | None:
    raw = run.get(block_key)
    if not isinstance(raw, dict):
        return None
    values = []
    for task in tasks:
        block = raw.get(task)
        if not isinstance(block, dict):
            continue
        value = as_float(block.get(field))
        if value is not None:
            values.append(value)
    return mean(values)


def summarize(label: str, path: Path) -> dict[str, float | str | None]:
    runs = load_runs(path)
    bwt_values = metric_values(runs, "bwt")
    avg_values = metric_values(runs, "avg_acc")
    fm_values = metric_values(runs, "forgetting") or metric_values(runs, "avg_forgetting")
    bwt_cal_values = metric_values(runs, "calibrated_bwt")

    d_values = []
    strict_diag_values = []
    masked_values = []
    calibrated_values = []
    gap_values = []
    diag_negative_values = []
    diag_same_values = []
    diag_previous_values = []
    first_negative_values = []
    first_previous_values = []
    first_later_values = []

    for run in runs:
        tasks = old_task_keys(run)
        if not tasks:
            continue
        task_count = len(tasks)

        d = dict_mean(run, "calibrated_diagonal_gain", tasks)
        if d is not None:
            d_values.append(d)
        strict_diag = diagonal_mean(run, task_count)
        if strict_diag is not None:
            strict_diag_values.append(strict_diag)
        masked = dict_mean(run, "task_masked_diagonal", tasks)
        if masked is not None:
            masked_values.append(masked)
        calibrated = dict_mean(run, "calibrated_diagonal", tasks)
        if calibrated is not None:
            calibrated_values.append(calibrated)
        gap = dict_mean(run, "global_diagonal_gap", tasks)
        if gap is not None:
            gap_values.append(gap)

        for block_key, target_lists in [
            (
                "diagonal_margin_source",
                (diag_negative_values, diag_same_values, diag_previous_values, None),
            ),
            (
                "first_replay_margin_source",
                (first_negative_values, None, first_previous_values, first_later_values),
            ),
        ]:
            negative, same, previous, later = target_lists
            value = source_field_mean(run, block_key, tasks, "negative_rate")
            if value is not None:
                negative.append(value)
            if same is not None:
                value = source_field_mean(run, block_key, tasks, "negative_same_task_pct")
                if value is not None:
                    same.append(value)
            value = source_field_mean(run, block_key, tasks, "negative_previous_task_pct")
            if value is not None:
                previous.append(value)
            if later is not None:
                value = source_field_mean(run, block_key, tasks, "negative_later_seen_task_pct")
                if value is not None:
                    later.append(value)

    return {
        "label": label,
        "runs": len(runs),
        "avg_acc": mean(avg_values),
        "avg_acc_std": pstdev(avg_values),
        "bwt": mean(bwt_values),
        "bwt_std": pstdev(bwt_values),
        "fm": mean(fm_values),
        "fm_std": pstdev(fm_values),
        "d": mean(d_values),
        "d_std": pstdev(d_values),
        "bwt_cal": mean(bwt_cal_values),
        "bwt_cal_std": pstdev(bwt_cal_values),
        "strict_diag": mean(strict_diag_values),
        "masked_diag": mean(masked_values),
        "cal_diag": mean(calibrated_values),
        "masked_gap": mean(gap_values),
        "diag_negative": mean(diag_negative_values),
        "diag_same": mean(diag_same_values),
        "diag_previous": mean(diag_previous_values),
        "first_negative": mean(first_negative_values),
        "first_previous": mean(first_previous_values),
        "first_later": mean(first_later_values),
        "path": str(path),
    }


def render_row(summary: dict[str, float | str | None]) -> str:
    return (
        "| {label} | {runs} | {avg} +/- {avg_std} | {bwt} +/- {bwt_std} | "
        "{d} | {bcal} | {gap} | {diag_neg} | {diag_prev} | {first_neg} |"
    ).format(
        label=summary["label"],
        runs=summary["runs"],
        avg=fmt(summary.get("avg_acc")),
        avg_std=fmt(summary.get("avg_acc_std")),
        bwt=fmt(summary.get("bwt")),
        bwt_std=fmt(summary.get("bwt_std")),
        d=fmt(summary.get("d")),
        bcal=fmt(summary.get("bwt_cal")),
        gap=fmt(summary.get("masked_gap")),
        diag_neg=fmt(summary.get("diag_negative")),
        diag_prev=fmt(summary.get("diag_previous")),
        first_neg=fmt(summary.get("first_negative")),
    )


def render_report(summaries: list[dict[str, float | str | None]]) -> str:
    lines = [
        "# CIFAR-100 BWT Margin Source Summary",
        "",
        "All values are percentages or percentage points. The last task is excluded from BWT-related averages.",
        "",
        "| Mode | Runs | Avg Acc | BWT | D | BWT_cal | Masked gap | Diag neg margin | Diag old-rival | First replay neg margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(render_row(summary) for summary in summaries)

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "`D = R_cal[i,i] - R[i,i]` is the cleaned-diagonal correction.",
            "",
            "`BWT_cal = R[T-1,i] - R_cal[i,i]` is the residual transfer after replacing the ordinary diagonal with the cleaned diagonal.",
            "",
            "`Diag old-rival` is the share of negative global margins whose strongest rival comes from an older task.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, path = value.split("=", 1)
    if not label:
        raise argparse.ArgumentTypeError("empty label")
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize BWT, cleaned diagonal, and margin-source diagnostics."
    )
    parser.add_argument(
        "--run",
        action="append",
        type=parse_run,
        required=True,
        help="Run summary in LABEL=PATH form. Can be passed multiple times.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = []
    for label, path in args.run:
        summaries.append(summarize(label, path))
    text = render_report(summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
