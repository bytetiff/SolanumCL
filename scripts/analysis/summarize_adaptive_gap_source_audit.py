"""Summarize leakage-safe adaptive head-alignment gap-source audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNS_ROOT = ROOT / "reports" / "runs"
DEFAULT_OUTPUT = (
    ROOT
    / "reports"
    / "sgfr-bwt-analysis"
    / "adaptive_gap_source_audit.md"
)


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(value) for value in values if value is not None]
    return sum(xs) / len(xs) if xs else None


def _std(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(value) for value in values if value is not None]
    if not xs:
        return None
    if len(xs) < 2:
        return 0.0
    mean = sum(xs) / len(xs)
    return math.sqrt(sum((value - mean) ** 2 for value in xs) / (len(xs) - 1))


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_summary(run_dir: Path) -> tuple[Optional[dict[str, Any]], Optional[Path]]:
    summary_files = sorted(run_dir.glob("*results.json"))
    if summary_files:
        return _load_json(summary_files[0]), summary_files[0]

    run_files = sorted(run_dir.glob("run_*_result.json"))
    if not run_files:
        return None, None

    results = [_load_json(path) for path in run_files]
    return {
        "avg_acc": _metric_summary(results, "avg_acc"),
        "bwt": _metric_summary(results, "bwt"),
        "fm": _metric_summary(results, "avg_forgetting"),
        "all_results": results,
    }, run_files[0]


def _metric_summary(results: list[dict[str, Any]], key: str) -> dict[str, Optional[float]]:
    values = [result.get(key) for result in results]
    return {"mean": _mean(values), "std": _std(values)}


def _summary_metric(summary: dict[str, Any], key: str) -> tuple[Optional[float], Optional[float]]:
    item = summary.get(key, {})
    if not isinstance(item, dict):
        return None, None
    return item.get("mean"), item.get("std")


def _as_float(value: Any) -> Optional[float]:
    return float(value) if value is not None else None


def _run_key(result: dict[str, Any], fallback_index: int) -> str:
    if result.get("run_id") is not None:
        return f"run:{result['run_id']}"
    if result.get("seed") is not None:
        return f"seed:{result['seed']}"
    return f"index:{fallback_index}"


def _run_diagnostics(result: dict[str, Any]) -> dict[str, Optional[float]]:
    values: dict[str, Optional[float]] = {
        "avg": _as_float(result.get("avg_acc")),
        "bwt": _as_float(result.get("bwt")),
        "fm": _as_float(result.get("avg_forgetting")),
        "BWT_cal": _as_float(result.get("calibrated_bwt")),
        "D": None,
        "net_crossing": None,
        "mean_gap": None,
        "mean_k": None,
        "mean_gate_scale": None,
    }

    gains = result.get("calibrated_diagonal_gain") or {}
    if gains:
        vals = [float(value) for value in gains.values()]
        old_task_vals = vals[:-1] if len(vals) > 1 else vals
        values["D"] = _mean(old_task_vals)

    crossing_values: list[float] = []
    crossings = result.get("calibrated_margin_crossing") or {}
    for crossing in crossings.values():
        if not isinstance(crossing, dict):
            continue
        if crossing.get("net_crossing") is not None:
            crossing_values.append(float(crossing["net_crossing"]))
        elif crossing.get("neg_to_pos") is not None and crossing.get("pos_to_neg") is not None:
            crossing_values.append(float(crossing["neg_to_pos"]) - float(crossing["pos_to_neg"]))
    values["net_crossing"] = _mean(crossing_values)

    gaps: list[float] = []
    steps: list[float] = []
    scales: list[float] = []
    head_alignment = result.get("head_alignment") or {}
    if isinstance(head_alignment, dict):
        for item in head_alignment.values():
            if not isinstance(item, dict):
                continue
            if item.get("gap") is not None:
                gaps.append(float(item["gap"]))
            if item.get("effective_steps") is not None:
                steps.append(float(item["effective_steps"]))
            if item.get("gate_scale") is not None:
                scales.append(float(item["gate_scale"]))
    values["mean_gap"] = _mean(gaps)
    values["mean_k"] = _mean(steps)
    values["mean_gate_scale"] = _mean(scales)

    return values


def _run_values(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, float]] = {
        "avg": {},
        "bwt": {},
        "fm": {},
        "D": {},
        "BWT_cal": {},
        "net_crossing": {},
        "mean_gap": {},
        "mean_k": {},
        "mean_gate_scale": {},
    }
    for index, result in enumerate(summary.get("all_results", [])):
        key = _run_key(result, index)
        for metric, value in _run_diagnostics(result).items():
            if value is not None:
                values[metric][key] = value
    return values


def _summarize_run_values(values: dict[str, dict[str, float]]) -> dict[str, Optional[float]]:
    summary: dict[str, Optional[float]] = {}
    for metric, metric_values in values.items():
        summary[metric] = _mean(metric_values.values())
        summary[f"{metric}_std"] = _std(metric_values.values())
    return summary


def _fmt(value: Optional[float], signed: bool = False) -> str:
    if value is None:
        return "MISSING"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _metric_cell(mean: Optional[float], std: Optional[float], signed: bool = False) -> str:
    if mean is None:
        return "MISSING"
    sign = "+" if signed else ""
    return f"{mean:{sign}.2f} +/- {std or 0.0:.2f}"


def _expand_csv(items: list[str]) -> list[str]:
    values: list[str] = []
    for item in items:
        values.extend(part.strip() for part in item.split(",") if part.strip())
    return values


def _candidate_dirs(
    runs_root: Path,
    backbone: str,
    strategy: str,
    gap_source: str,
) -> list[Path]:
    dirs = [
        runs_root / f"cifar100_replay_halign_{backbone}_{strategy}_adaptive100",
    ]
    if gap_source == "train":
        dirs = [
            runs_root / f"cifar100_replay_halign_{backbone}_{strategy}_adaptive100_gsrctrain",
        ]

    if strategy == "spectral_weighted":
        dirs.extend(
            [
                runs_root / (
                    f"sgfr_cifar100_{backbone}_spectral_weighted_"
                    "adapthalign100_gap10-35"
                    + ("_gsrctrain" if gap_source == "train" else "")
                ),
                runs_root / (
                    "sgfr_cifar100_spectral_weighted_"
                    "adapthalign100_gap10-35"
                    + ("_gsrctrain" if gap_source == "train" else "")
                ),
            ]
        )
    return dirs


def _row(
    *,
    runs_root: Path,
    backbone: str,
    strategy: str,
    gap_source: str,
) -> dict[str, Any]:
    for run_dir in _candidate_dirs(runs_root, backbone, strategy, gap_source):
        summary, summary_file = _load_summary(run_dir)
        if summary is not None:
            avg, avg_std = _summary_metric(summary, "avg_acc")
            bwt, bwt_std = _summary_metric(summary, "bwt")
            fm, fm_std = _summary_metric(summary, "fm")
            values = _run_values(summary)
            return {
                "backbone": backbone,
                "strategy": strategy,
                "gap_source": gap_source,
                "avg": avg,
                "avg_std": avg_std,
                "bwt": bwt,
                "bwt_std": bwt_std,
                "fm": fm,
                "fm_std": fm_std,
                **_summarize_run_values(values),
                "run_values": values,
                "summary_file": str(summary_file),
            }

    return {
        "backbone": backbone,
        "strategy": strategy,
        "gap_source": gap_source,
        "missing": True,
        "run_dir": str(_candidate_dirs(runs_root, backbone, strategy, gap_source)[0]),
    }


def _paired_source_delta_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row.get("missing"):
            continue
        grouped.setdefault((row["backbone"], row["strategy"]), {})[row["gap_source"]] = row

    metrics = ["avg", "fm", "D", "BWT_cal", "net_crossing", "mean_gap", "mean_k"]
    delta_rows: list[dict[str, Any]] = []
    for (backbone, strategy), source_rows in grouped.items():
        test_row = source_rows.get("test")
        train_row = source_rows.get("train")
        if test_row is None or train_row is None:
            continue
        test_values = test_row.get("run_values") or {}
        train_values = train_row.get("run_values") or {}
        keys = set(test_values.get("avg", {})) & set(train_values.get("avg", {}))
        deltas: dict[str, list[float]] = {metric: [] for metric in metrics}
        for key in sorted(keys):
            for metric in metrics:
                test_metric = test_values.get(metric, {})
                train_metric = train_values.get(metric, {})
                if key in test_metric and key in train_metric:
                    deltas[metric].append(train_metric[key] - test_metric[key])

        row: dict[str, Any] = {
            "backbone": backbone,
            "strategy": strategy,
            "n": len(keys),
        }
        for metric in metrics:
            row[f"delta_{metric}"] = _mean(deltas[metric])
            row[f"delta_{metric}_std"] = _std(deltas[metric])
        delta_rows.append(row)
    return delta_rows


def build_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Adaptive head-alignment gap-source audit",
        "",
        "Protocol: Seq-CIFAR-100, adaptive post-task head alignment, `Kmax=100`, "
        "`gap=10..35`, frozen backbone, `budget=50`, `epochs=20`, "
        "`replay_loss_scope=old`, `new_loss_scope=task`, `R_cal=200`.",
        "",
        "`gap_source=test` is diagnostic/oracle-style. `gap_source=train` is leakage-safe for a method claim.",
        "",
        "| Backbone | Replay selection | Gap source | Avg Acc | BWT | FM | D | BWT_cal | Net crossing | Mean gap | Mean K | Mean scale |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row.get("missing"):
            lines.append(
                f"| {row['backbone']} | {row['strategy']} | {row['gap_source']} | "
                "MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |"
            )
            continue
        lines.append(
            f"| {row['backbone']} | {row['strategy']} | {row['gap_source']} | "
            f"{_metric_cell(row.get('avg'), row.get('avg_std'))} | "
            f"{_metric_cell(row.get('bwt'), row.get('bwt_std'), signed=True)} | "
            f"{_metric_cell(row.get('fm'), row.get('fm_std'))} | "
            f"{_metric_cell(row.get('D'), row.get('D_std'), signed=True)} | "
            f"{_metric_cell(row.get('BWT_cal'), row.get('BWT_cal_std'), signed=True)} | "
            f"{_metric_cell(row.get('net_crossing'), row.get('net_crossing_std'), signed=True)} | "
            f"{_metric_cell(row.get('mean_gap'), row.get('mean_gap_std'), signed=True)} | "
            f"{_metric_cell(row.get('mean_k'), row.get('mean_k_std'))} | "
            f"{_metric_cell(row.get('mean_gate_scale'), row.get('mean_gate_scale_std'))} |"
        )

    delta_rows = _paired_source_delta_rows(rows)
    if delta_rows:
        lines.extend(
            [
                "",
                "## Paired train-minus-test deltas",
                "",
                "Deltas are matched by `run_id`. Small deltas indicate that the leakage-safe train gate tracks the diagnostic test gate.",
                "",
                "| Backbone | Replay selection | N | Delta Avg Acc | Delta FM | Delta D | Delta BWT_cal | Delta Net crossing | Delta mean gap | Delta mean K |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in delta_rows:
            lines.append(
                f"| {row['backbone']} | {row['strategy']} | {row['n']} | "
                f"{_metric_cell(row.get('delta_avg'), row.get('delta_avg_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_fm'), row.get('delta_fm_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_D'), row.get('delta_D_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_BWT_cal'), row.get('delta_BWT_cal_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_net_crossing'), row.get('delta_net_crossing_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_mean_gap'), row.get('delta_mean_gap_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_mean_k'), row.get('delta_mean_k_std'), signed=True)} |"
            )

    lines.extend(
        [
            "",
            "Reading rule:",
            "",
            "- If train-source `Mean K`, `D`, and `Avg Acc` are close to test-source values, adaptive alignment can be treated as method-safe.",
            "- If train-source behavior diverges strongly, adaptive alignment remains diagnostic unless the gate is redesigned.",
            "- Ordinary `BWT` is secondary because it changes when the diagonal is cleaned.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        action="append",
        dest="backbones",
        default=[],
        help="Backbone name. Can be passed multiple times or as comma-separated values.",
    )
    parser.add_argument(
        "--strategy",
        action="append",
        dest="strategies",
        default=[],
        help="Replay selection strategy. Can be passed multiple times.",
    )
    parser.add_argument(
        "--gap-source",
        action="append",
        dest="gap_sources",
        default=[],
        choices=["test", "train"],
    )
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    backbones = _expand_csv(args.backbones) or ["convnext_tiny", "swin_t"]
    strategies = _expand_csv(args.strategies) or ["spectral_weighted"]
    gap_sources = _expand_csv(args.gap_sources) or ["test", "train"]

    rows = [
        _row(
            runs_root=args.runs_root,
            backbone=backbone,
            strategy=strategy,
            gap_source=gap_source,
        )
        for backbone in backbones
        for strategy in strategies
        for gap_source in gap_sources
    ]

    markdown = build_markdown(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
