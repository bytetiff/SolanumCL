"""Summarize replay-strategy x head-alignment ablation results."""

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
    / "replay_head_alignment_ablation.md"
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


def _metric_summary(results: list[dict[str, Any]], key: str) -> dict[str, Optional[float]]:
    values = [result.get(key) for result in results]
    return {"mean": _mean(values), "std": _std(values)}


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


def _summary_metric(summary: dict[str, Any], key: str) -> tuple[Optional[float], Optional[float]]:
    item = summary.get(key, {})
    if not isinstance(item, dict):
        return None, None
    return item.get("mean"), item.get("std")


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
        "effective_steps": None,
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

    effective_steps: list[float] = []
    head_alignment = result.get("head_alignment") or {}
    if isinstance(head_alignment, dict):
        for item in head_alignment.values():
            if isinstance(item, dict) and item.get("effective_steps") is not None:
                effective_steps.append(float(item["effective_steps"]))
    values["effective_steps"] = _mean(effective_steps)

    return values


def _as_float(value: Any) -> Optional[float]:
    return float(value) if value is not None else None


def _run_values(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, float]] = {
        "avg": {},
        "bwt": {},
        "fm": {},
        "D": {},
        "BWT_cal": {},
        "net_crossing": {},
        "effective_steps": {},
    }
    for index, result in enumerate(summary.get("all_results", [])):
        key = _run_key(result, index)
        for metric, value in _run_diagnostics(result).items():
            if value is not None:
                values[metric][key] = value
    return values


def _diagnostics(summary: dict[str, Any]) -> dict[str, Optional[float]]:
    values = _run_values(summary)
    return {
        "D": _mean(values["D"].values()),
        "D_std": _std(values["D"].values()),
        "BWT_cal": _mean(values["BWT_cal"].values()),
        "BWT_cal_std": _std(values["BWT_cal"].values()),
        "net_crossing": _mean(values["net_crossing"].values()),
        "net_crossing_std": _std(values["net_crossing"].values()),
        "effective_steps": _mean(values["effective_steps"].values()),
        "effective_steps_std": _std(values["effective_steps"].values()),
        "run_values": values,
    }


def _fmt(value: Optional[float], signed: bool = False) -> str:
    if value is None:
        return "MISSING"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _steps_cell(row: dict[str, Any]) -> str:
    if row.get("mode") == "baseline":
        return "n/a"
    return _metric_cell(row.get("effective_steps"), row.get("effective_steps_std"))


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


def _row(
    *,
    runs_root: Path,
    backbone: str,
    strategy: str,
    mode: str,
) -> dict[str, Any]:
    run_dir = runs_root / f"cifar100_replay_halign_{backbone}_{strategy}_{mode}"
    summary, summary_file = _load_summary(run_dir)
    if summary is None and strategy == "spectral_weighted":
        legacy_mode_to_dir = {
            "baseline": f"sgfr_cifar100_{backbone}_spectral_weighted",
            "halign50": f"sgfr_cifar100_{backbone}_spectral_weighted_halign50",
            "halign100": f"sgfr_cifar100_{backbone}_spectral_weighted_halign100",
            "adaptive100": (
                f"sgfr_cifar100_{backbone}_spectral_weighted_"
                "adapthalign100_gap10-35"
            ),
        }
        legacy_dir = legacy_mode_to_dir.get(mode)
        if legacy_dir is not None:
            summary, summary_file = _load_summary(runs_root / legacy_dir)
    if summary is None:
        return {
            "backbone": backbone,
            "strategy": strategy,
            "mode": mode,
            "missing": True,
            "run_dir": str(run_dir),
        }

    avg, avg_std = _summary_metric(summary, "avg_acc")
    bwt, bwt_std = _summary_metric(summary, "bwt")
    fm, fm_std = _summary_metric(summary, "fm")
    return {
        "backbone": backbone,
        "strategy": strategy,
        "mode": mode,
        "avg": avg,
        "avg_std": avg_std,
        "bwt": bwt,
        "bwt_std": bwt_std,
        "fm": fm,
        "fm_std": fm_std,
        **_diagnostics(summary),
        "summary_file": str(summary_file),
    }


def build_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Replay selection x post-task head alignment",
        "",
        "Protocol: Seq-CIFAR-100, frozen backbone, `budget=50`, `epochs=20`, "
        "`replay_loss_scope=old`, `new_loss_scope=task`, `R_cal=200`.",
        "",
        "| Backbone | Replay selection | Alignment | Avg Acc | BWT | FM | D | BWT_cal | Net crossing | Mean K |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row.get("missing"):
            lines.append(
                f"| {row['backbone']} | {row['strategy']} | {row['mode']} | "
                "MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |"
            )
            continue
        lines.append(
            f"| {row['backbone']} | {row['strategy']} | {row['mode']} | "
            f"{_metric_cell(row.get('avg'), row.get('avg_std'))} | "
            f"{_metric_cell(row.get('bwt'), row.get('bwt_std'), signed=True)} | "
            f"{_metric_cell(row.get('fm'), row.get('fm_std'))} | "
            f"{_metric_cell(row.get('D'), row.get('D_std'), signed=True)} | "
            f"{_metric_cell(row.get('BWT_cal'), row.get('BWT_cal_std'), signed=True)} | "
            f"{_metric_cell(row.get('net_crossing'), row.get('net_crossing_std'), signed=True)} | "
            f"{_steps_cell(row)} |"
        )

    best_rows = _best_alignment_rows(rows)
    if best_rows:
        lines.extend(
            [
                "",
                "## Best retention-aware alignment vs baseline",
                "",
                "Best alignment is selected by `Avg Acc - FM`; deltas are measured against the matching baseline.",
                "",
                "| Backbone | Replay selection | Best alignment | Delta Avg Acc | Delta FM | Delta D |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for row in best_rows:
            lines.append(
                f"| {row['backbone']} | {row['strategy']} | {row['mode']} | "
                f"{_fmt(row.get('delta_avg'), signed=True)} | "
                f"{_fmt(row.get('delta_fm'), signed=True)} | "
                f"{_fmt(row.get('delta_D'), signed=True)} |"
            )

    paired_rows = _paired_delta_rows(rows)
    if paired_rows:
        lines.extend(
            [
                "",
                "## Paired deltas vs baseline",
                "",
                "Deltas are matched by `run_id` within each `backbone x replay selection` group.",
                "",
                "| Backbone | Replay selection | Alignment | N | Delta Avg Acc | Delta FM | Delta D | Delta BWT_cal | Delta Net crossing |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in paired_rows:
            lines.append(
                f"| {row['backbone']} | {row['strategy']} | {row['mode']} | {row['n']} | "
                f"{_metric_cell(row.get('delta_avg'), row.get('delta_avg_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_fm'), row.get('delta_fm_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_D'), row.get('delta_D_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_BWT_cal'), row.get('delta_BWT_cal_std'), signed=True)} | "
                f"{_metric_cell(row.get('delta_net_crossing'), row.get('delta_net_crossing_std'), signed=True)} |"
            )

    lines.extend(
        [
            "",
            "Reading rule:",
            "",
            "- `random` and `kcenter` test whether head alignment is independent of SGFR's spectral selection.",
            "- `D` should fall if the intervention removes diagonal underestimation.",
            "- `Avg Acc` and `FM` decide whether the intervention is useful rather than only diagnostic.",
            "- Ordinary `BWT` is secondary because it can decrease when the diagonal is cleaned.",
            "",
        ]
    )
    return "\n".join(lines)


def _utility(row: dict[str, Any]) -> Optional[float]:
    avg = row.get("avg")
    fm = row.get("fm")
    if avg is None or fm is None:
        return None
    return float(avg) - float(fm)


def _best_alignment_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("missing"):
            continue
        grouped.setdefault((row["backbone"], row["strategy"]), []).append(row)

    best_rows: list[dict[str, Any]] = []
    for (backbone, strategy), group in grouped.items():
        baseline = next((row for row in group if row["mode"] == "baseline"), None)
        candidates = [row for row in group if row["mode"] != "baseline"]
        if baseline is None or not candidates:
            continue

        best = max(
            candidates,
            key=lambda row: (
                _utility(row) if _utility(row) is not None else float("-inf"),
                row.get("avg") if row.get("avg") is not None else float("-inf"),
                -(row.get("D") if row.get("D") is not None else float("inf")),
            ),
        )
        best_rows.append(
            {
                "backbone": backbone,
                "strategy": strategy,
                "mode": best["mode"],
                "delta_avg": (
                    float(best["avg"]) - float(baseline["avg"])
                    if best.get("avg") is not None and baseline.get("avg") is not None
                    else None
                ),
                "delta_fm": (
                    float(best["fm"]) - float(baseline["fm"])
                    if best.get("fm") is not None and baseline.get("fm") is not None
                    else None
                ),
                "delta_D": (
                    float(best["D"]) - float(baseline["D"])
                    if best.get("D") is not None and baseline.get("D") is not None
                    else None
                ),
            }
        )

    return best_rows


def _paired_delta_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("missing"):
            continue
        grouped.setdefault((row["backbone"], row["strategy"]), []).append(row)

    paired_rows: list[dict[str, Any]] = []
    metrics = ["avg", "fm", "D", "BWT_cal", "net_crossing"]
    for (backbone, strategy), group in grouped.items():
        baseline = next((row for row in group if row["mode"] == "baseline"), None)
        if baseline is None:
            continue
        baseline_values = baseline.get("run_values") or {}
        for candidate in [row for row in group if row["mode"] != "baseline"]:
            candidate_values = candidate.get("run_values") or {}
            paired: dict[str, list[float]] = {metric: [] for metric in metrics}
            keys = set(baseline_values.get("avg", {})) & set(candidate_values.get("avg", {}))
            for key in sorted(keys):
                for metric in metrics:
                    base_metric_values = baseline_values.get(metric, {})
                    candidate_metric_values = candidate_values.get(metric, {})
                    if key in base_metric_values and key in candidate_metric_values:
                        paired[metric].append(candidate_metric_values[key] - base_metric_values[key])

            row: dict[str, Any] = {
                "backbone": backbone,
                "strategy": strategy,
                "mode": candidate["mode"],
                "n": len(keys),
            }
            for metric in metrics:
                row[f"delta_{metric}"] = _mean(paired[metric])
                row[f"delta_{metric}_std"] = _std(paired[metric])
            paired_rows.append(row)

    return paired_rows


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
        "--mode",
        action="append",
        dest="modes",
        default=[],
        help="Alignment mode. Can be passed multiple times.",
    )
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    backbones = _expand_csv(args.backbones) or ["convnext_tiny"]
    strategies = _expand_csv(args.strategies) or ["random", "kcenter", "spectral_weighted"]
    modes = _expand_csv(args.modes) or ["baseline", "halign50", "halign100", "adaptive100"]

    rows = [
        _row(
            runs_root=args.runs_root,
            backbone=backbone,
            strategy=strategy,
            mode=mode,
        )
        for backbone in backbones
        for strategy in strategies
        for mode in modes
    ]

    markdown = build_markdown(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
