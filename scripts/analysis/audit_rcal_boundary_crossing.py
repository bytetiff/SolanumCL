from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


DEFAULT_OUTPUT = Path("reports/sgfr-bwt-analysis/rcal_boundary_crossing_audit.md")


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


def to_float(value: Any) -> float | None:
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


def corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / math.sqrt(vx * vy)


def task_names(run: dict[str, Any]) -> list[str]:
    names = run.get("task_names")
    if isinstance(names, list) and names:
        return [str(name) for name in names]
    gains = run.get("calibrated_diagonal_gain")
    if isinstance(gains, dict):
        return sorted(str(name) for name in gains)
    return []


def task_value(run: dict[str, Any], block: str, task: str, field: str | None = None) -> float | None:
    raw = run.get(block)
    if not isinstance(raw, dict):
        return None
    value = raw.get(task)
    if field is not None:
        if not isinstance(value, dict):
            return None
        value = value.get(field)
    return to_float(value)


def task_mean(runs: list[dict[str, Any]], block: str, task: str, field: str | None = None) -> float | None:
    values = []
    for run in runs:
        value = task_value(run, block, task, field)
        if value is not None:
            values.append(value)
    return mean(values)


def task_std(runs: list[dict[str, Any]], block: str, task: str, field: str | None = None) -> float | None:
    values = []
    for run in runs:
        value = task_value(run, block, task, field)
        if value is not None:
            values.append(value)
    return pstdev(values)


def collect_task_pairs(
    runs: list[dict[str, Any]],
    tasks: list[str],
    x_block: str,
    x_field: str | None,
    y_block: str,
    y_field: str | None,
) -> tuple[list[float], list[float]]:
    xs = []
    ys = []
    for task in tasks:
        x = task_mean(runs, x_block, task, x_field)
        y = task_mean(runs, y_block, task, y_field)
        if x is not None and y is not None:
            xs.append(x)
            ys.append(y)
    return xs, ys


def summarize(label: str, path: Path) -> dict[str, Any]:
    runs = load_runs(path)
    names = task_names(runs[0])
    old_tasks = names[:-1]
    has_crossing = any(isinstance(run.get("calibrated_margin_crossing"), dict) for run in runs)

    values: dict[str, list[float]] = {
        "d": [],
        "neg_to_pos": [],
        "pos_to_neg": [],
        "net_crossing": [],
        "positive_rate_gain": [],
        "mean_margin_gain": [],
        "accounting_error": [],
    }

    for run in runs:
        for task in old_tasks:
            d = task_value(run, "calibrated_diagonal_gain", task)
            crossing = run.get("calibrated_margin_crossing")
            if d is None or not isinstance(crossing, dict) or not isinstance(crossing.get(task), dict):
                continue
            block = crossing[task]
            pos_gain = to_float(block.get("positive_rate_gain"))
            if pos_gain is not None:
                values["accounting_error"].append(abs(d - pos_gain))
            values["d"].append(d)
            for field in [
                "neg_to_pos",
                "pos_to_neg",
                "net_crossing",
                "positive_rate_gain",
                "mean_margin_gain",
            ]:
                value = to_float(block.get(field))
                if value is not None:
                    values[field].append(value)

    d_by_task, net_by_task = collect_task_pairs(
        runs,
        old_tasks,
        "calibrated_diagonal_gain",
        None,
        "calibrated_margin_crossing",
        "net_crossing",
    )
    d_by_task2, neg_to_pos_by_task = collect_task_pairs(
        runs,
        old_tasks,
        "calibrated_diagonal_gain",
        None,
        "calibrated_margin_crossing",
        "neg_to_pos",
    )
    d_by_task3, margin_gain_by_task = collect_task_pairs(
        runs,
        old_tasks,
        "calibrated_diagonal_gain",
        None,
        "calibrated_margin_crossing",
        "mean_margin_gain",
    )

    return {
        "label": label,
        "path": str(path),
        "runs": len(runs),
        "old_tasks": old_tasks,
        "has_crossing": has_crossing,
        "d": mean(values["d"]),
        "d_std": pstdev(values["d"]),
        "neg_to_pos": mean(values["neg_to_pos"]),
        "pos_to_neg": mean(values["pos_to_neg"]),
        "net_crossing": mean(values["net_crossing"]),
        "positive_rate_gain": mean(values["positive_rate_gain"]),
        "mean_margin_gain": mean(values["mean_margin_gain"]),
        "accounting_error": mean(values["accounting_error"]),
        "corr_d_net": corr(d_by_task, net_by_task),
        "corr_d_neg_to_pos": corr(d_by_task2, neg_to_pos_by_task),
        "corr_d_margin_gain": corr(d_by_task3, margin_gain_by_task),
        "per_task": [
            {
                "task": task,
                "d": task_mean(runs, "calibrated_diagonal_gain", task),
                "d_std": task_std(runs, "calibrated_diagonal_gain", task),
                "neg_to_pos": task_mean(runs, "calibrated_margin_crossing", task, "neg_to_pos"),
                "pos_to_neg": task_mean(runs, "calibrated_margin_crossing", task, "pos_to_neg"),
                "net_crossing": task_mean(runs, "calibrated_margin_crossing", task, "net_crossing"),
                "mean_margin_gain": task_mean(
                    runs,
                    "calibrated_margin_crossing",
                    task,
                    "mean_margin_gain",
                ),
            }
            for task in old_tasks
        ],
    }


def render_summary_table(summaries: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Mode | Runs | D | neg->pos | pos->neg | net crossing | margin gain | abs(D - pos_gain) | corr(D, net) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        if not summary["has_crossing"]:
            lines.append(
                f"| {summary['label']} | {summary['runs']} | missing | missing | missing | missing | missing | missing | missing |"
            )
            continue
        lines.append(
            "| {label} | {runs} | {d} +/- {d_std} | {neg_to_pos} | {pos_to_neg} | "
            "{net} | {margin_gain} | {err} | {corr} |".format(
                label=summary["label"],
                runs=summary["runs"],
                d=fmt(summary["d"]),
                d_std=fmt(summary["d_std"]),
                neg_to_pos=fmt(summary["neg_to_pos"]),
                pos_to_neg=fmt(summary["pos_to_neg"]),
                net=fmt(summary["net_crossing"]),
                margin_gain=fmt(summary["mean_margin_gain"]),
                err=fmt(summary["accounting_error"]),
                corr=fmt(summary["corr_d_net"]),
            )
        )
    return lines


def render_per_task_table(summary: dict[str, Any]) -> list[str]:
    lines = [
        f"## {summary['label']}",
        "",
        f"Source: `{summary['path']}`.",
        "",
    ]
    if not summary["has_crossing"]:
        lines.extend(
            [
                "This run summary has no `calibrated_margin_crossing` field.",
                "",
                "Rerun SGFR after the R_cal boundary-crossing instrumentation.",
                "",
            ]
        )
        return lines

    lines.extend(
        [
            "| Task | D | neg->pos | pos->neg | net crossing | mean margin gain |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["per_task"]:
        lines.append(
            "| {task} | {d} | {neg_to_pos} | {pos_to_neg} | {net} | {mgain} |".format(
                task=row["task"],
                d=fmt(row["d"]),
                neg_to_pos=fmt(row["neg_to_pos"]),
                pos_to_neg=fmt(row["pos_to_neg"]),
                net=fmt(row["net_crossing"]),
                mgain=fmt(row["mean_margin_gain"]),
            )
        )
    lines.extend(
        [
            "",
            f"corr(D, net crossing) = {fmt(summary['corr_d_net'])}",
            "",
            f"corr(D, neg->pos) = {fmt(summary['corr_d_neg_to_pos'])}",
            "",
            f"corr(D, mean margin gain) = {fmt(summary['corr_d_margin_gain'])}",
            "",
        ]
    )
    return lines


def render_report(summaries: list[dict[str, Any]]) -> str:
    lines = [
        "# R_cal Boundary-Crossing Audit",
        "",
        "This audit checks whether the cleaned-diagonal gain D is explained by actual global-margin sign changes after replay-only head calibration.",
        "",
        "Definitions:",
        "",
        "`D = R_cal[i,i] - R[i,i]`.",
        "",
        "`neg->pos` is the share of samples whose global margin changed from negative to positive.",
        "",
        "`pos->neg` is the reverse crossing.",
        "",
        "`net crossing = neg->pos - pos->neg`.",
        "",
        "If the implementation is consistent, `D` and `positive_rate_gain` should be almost identical up to rounding.",
        "",
        "## Summary",
        "",
    ]
    lines.extend(render_summary_table(summaries))
    lines.append("")
    for summary in summaries:
        lines.extend(render_per_task_table(summary))
    return "\n".join(lines)


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    label, path = value.split("=", 1)
    if not label:
        raise argparse.ArgumentTypeError("empty label")
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit R_cal margin boundary crossings.")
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
    summaries = [summarize(label, path) for label, path in args.run]
    text = render_report(summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
