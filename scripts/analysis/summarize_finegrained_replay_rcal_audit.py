"""Summarize fine-grained replay-selection R_cal audit against DER++."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNS_ROOT = ROOT / "reports" / "runs"
DEFAULT_OUTPUT = ROOT / "reports" / "sgfr-bwt-analysis" / "finegrained_replay_rcal_audit.md"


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
    return {"mean": _mean(result.get(key) for result in results), "std": _std(result.get(key) for result in results)}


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
    item = summary.get(key)
    if isinstance(item, dict):
        return item.get("mean"), item.get("std")
    if item is not None:
        return float(item), 0.0
    return None, None


def _as_float(value: Any) -> Optional[float]:
    return float(value) if value is not None else None


def _run_diagnostic(result: dict[str, Any], key: str) -> Optional[float]:
    if result.get(key) is not None:
        return _as_float(result.get(key))
    if key == "fm":
        return _as_float(result.get("avg_forgetting"))
    if key == "BWT_cal":
        return _as_float(result.get("calibrated_bwt"))

    if key == "D":
        gains = result.get("calibrated_diagonal_gain") or {}
        if gains:
            values = [float(value) for value in gains.values()]
            return _mean(values)

    if key == "net_crossing":
        crossings = result.get("calibrated_margin_crossing") or {}
        values: list[float] = []
        for crossing in crossings.values():
            if not isinstance(crossing, dict):
                continue
            if crossing.get("net_crossing") is not None:
                values.append(float(crossing["net_crossing"]))
            elif crossing.get("neg_to_pos") is not None and crossing.get("pos_to_neg") is not None:
                values.append(float(crossing["neg_to_pos"]) - float(crossing["pos_to_neg"]))
        return _mean(values)

    if key == "mean_gap":
        if result.get("mean_diagonal_gap") is not None:
            return _as_float(result.get("mean_diagonal_gap"))
        gaps = result.get("global_diagonal_gap") or result.get("diagonal_gap") or {}
        if gaps:
            return _mean(float(value) for value in gaps.values())

    return None


def _derive_summary(summary: dict[str, Any], key: str) -> tuple[Optional[float], Optional[float]]:
    direct_key = {
        "avg": "avg_acc",
        "bwt": "bwt",
        "fm": "fm",
        "mean_gap": "mean_diagonal_gap",
        "D": "D",
        "BWT_cal": "BWT_cal",
        "net_crossing": "net_crossing",
    }[key]
    mean, std = _summary_metric(summary, direct_key)
    if mean is not None:
        return mean, std

    values = [_run_diagnostic(result, key) for result in summary.get("all_results", [])]
    return _mean(values), _std(values)


def _fmt(mean: Optional[float], std: Optional[float], *, signed: bool = False) -> str:
    if mean is None:
        return "MISSING"
    sign = "+" if signed else ""
    return f"{mean:{sign}.2f} +/- {std or 0.0:.2f}"


def _candidate_dirs(runs_root: Path, dataset: str, method: str, budget: int) -> list[Path]:
    if method == "derpp":
        return [runs_root / f"derpp_{dataset}_diag"]
    return [
        runs_root / f"finegrained_replay_rcal_{dataset}_{method}_b{budget}",
        runs_root / f"sgfr_{dataset}_{method}_rcal200",
    ]


def _row(runs_root: Path, dataset: str, method: str, budget: int) -> dict[str, Any]:
    for run_dir in _candidate_dirs(runs_root, dataset, method, budget):
        summary, summary_file = _load_summary(run_dir)
        if summary is None:
            continue
        row = {
            "dataset": dataset,
            "method": method,
            "summary_file": str(summary_file),
        }
        for metric in ("avg", "bwt", "fm", "mean_gap", "D", "BWT_cal", "net_crossing"):
            mean, std = _derive_summary(summary, metric)
            row[metric] = mean
            row[f"{metric}_std"] = std
        return row
    return {"dataset": dataset, "method": method, "missing": True}


def build_markdown(rows: list[dict[str, Any]], budget: int) -> str:
    lines = [
        "# Fine-grained replay R_cal audit",
        "",
        "Protocol: frozen ConvNeXt-Tiny features, Class-IL, `R_cal=200`.",
        f"Replay-selection rows use `budget={budget}` per class "
        "(CUB-200: 5000 final exemplars; Stanford Cars: about 4900).",
        "DER++ rows use `buffer_size=5000`.",
        "",
        "| Dataset | Method | Avg Acc | BWT | FM | Gap | D | BWT_cal | Net crossing |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row.get("missing"):
            lines.append(
                f"| {row['dataset']} | {row['method']} | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING | MISSING |"
            )
            continue
        lines.append(
            f"| {row['dataset']} | {row['method']} | "
            f"{_fmt(row.get('avg'), row.get('avg_std'))} | "
            f"{_fmt(row.get('bwt'), row.get('bwt_std'), signed=True)} | "
            f"{_fmt(row.get('fm'), row.get('fm_std'))} | "
            f"{_fmt(row.get('mean_gap'), row.get('mean_gap_std'))} | "
            f"{_fmt(row.get('D'), row.get('D_std'), signed=True)} | "
            f"{_fmt(row.get('BWT_cal'), row.get('BWT_cal_std'), signed=True)} | "
            f"{_fmt(row.get('net_crossing'), row.get('net_crossing_std'), signed=True)} |"
        )

    lines.extend(
        [
            "",
            "Reading rule:",
            "",
            "- `D` is the calibrated diagonal correction.",
            "- `BWT_cal` is the residual backward transfer after cleaning the diagonal.",
            "- `Net crossing` should track `D` when the calibration gain is explained by global-margin boundary crossings.",
            "- Stanford Cars uses an internal stratified split from labeled train images (`split_seed=42`).",
            "",
            "Source summaries:",
            "",
        ]
    )
    for row in rows:
        if not row.get("missing"):
            lines.append(f"- `{row['dataset']} / {row['method']}`: `{row['summary_file']}`")
    lines.append("")
    return "\n".join(lines)


def _expand_csv(items: list[str]) -> list[str]:
    values: list[str] = []
    for item in items:
        values.extend(part.strip() for part in item.split(",") if part.strip())
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", action="append", dest="datasets", default=[])
    parser.add_argument("--strategy", action="append", dest="strategies", default=[])
    parser.add_argument("--budget", type=int, default=25)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    datasets = _expand_csv(args.datasets) or ["cub200", "stanford_cars"]
    strategies = _expand_csv(args.strategies) or ["random", "spectral_weighted"]
    methods = ["derpp", *strategies]
    rows = [
        _row(args.runs_root, dataset, method, args.budget)
        for dataset in datasets
        for method in methods
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_markdown(rows, args.budget), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
