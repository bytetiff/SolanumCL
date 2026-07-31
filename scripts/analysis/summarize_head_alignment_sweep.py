"""Summarize CIFAR-100 post-task head-alignment sweep results."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


ROOT = Path(__file__).resolve().parent.parent.parent


def _std(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in values if v is not None]
    if len(xs) < 2:
        return 0.0 if xs else None
    mean = sum(xs) / len(xs)
    return math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))


def _metric_summary(results: list[dict], key: str) -> dict:
    values = [result.get(key) for result in results]
    return {
        "mean": _mean(values),
        "std": _std(values),
    }


def _load_summary(run_dir: Path) -> tuple[Optional[dict], Optional[Path]]:
    files = sorted(run_dir.glob("*results.json"))
    if files:
        return json.loads(files[0].read_text(encoding="utf-8")), files[0]

    run_files = sorted(run_dir.glob("run_*_result.json"))
    if not run_files:
        return None, None

    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in run_files
    ]
    summary = {
        "avg_acc": _metric_summary(results, "avg_acc"),
        "bwt": _metric_summary(results, "bwt"),
        "fm": _metric_summary(results, "avg_forgetting"),
        "all_results": results,
    }
    return summary, run_files[0]


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in values if v is not None]
    return sum(xs) / len(xs) if xs else None


def _summary_metric(summary: dict, key: str) -> tuple[Optional[float], Optional[float]]:
    item = summary.get(key, {})
    return item.get("mean"), item.get("std")


def _diagnostics(summary: Optional[dict]) -> Dict[str, Optional[float]]:
    if summary is None:
        return {}

    d_per_run = []
    bwt_cal = []
    net_crossing = []
    rcal_gain_all = []

    for result in summary.get("all_results", []):
        if result.get("calibrated_bwt") is not None:
            bwt_cal.append(float(result["calibrated_bwt"]))

        gains = result.get("calibrated_diagonal_gain") or {}
        if gains:
            vals = [float(v) for v in gains.values()]
            rcal_gain_all.extend(vals)
            # Match standard BWT convention by excluding the final task where possible.
            old_task_vals = vals[:-1] if len(vals) > 1 else vals
            d_per_run.append(_mean(old_task_vals))

        crossings = result.get("calibrated_margin_crossing") or {}
        for crossing in crossings.values():
            if "net_crossing" in crossing:
                net_crossing.append(float(crossing["net_crossing"]))
            elif "neg_to_pos" in crossing and "pos_to_neg" in crossing:
                net_crossing.append(
                    float(crossing["neg_to_pos"]) - float(crossing["pos_to_neg"])
                )

    return {
        "D": _mean(d_per_run),
        "BWT_cal": _mean(bwt_cal),
        "R_cal_gain_all": _mean(rcal_gain_all),
        "net_crossing": _mean(net_crossing),
    }


def _fmt(value: Optional[float], *, signed: bool = False) -> str:
    if value is None:
        return "MISSING"
    return f"{value:+.2f}" if signed else f"{value:.2f}"


def _row(
    backbone: str,
    method: str,
    run_dir: Path,
) -> Dict[str, Any]:
    summary, summary_file = _load_summary(run_dir)
    if summary is None:
        return {
            "backbone": backbone,
            "method": method,
            "missing": True,
            "run_dir": str(run_dir),
        }

    avg, avg_std = _summary_metric(summary, "avg_acc")
    bwt, bwt_std = _summary_metric(summary, "bwt")
    fm, fm_std = _summary_metric(summary, "fm")
    return {
        "backbone": backbone,
        "method": method,
        "avg": avg,
        "avg_std": avg_std,
        "bwt": bwt,
        "bwt_std": bwt_std,
        "fm": fm,
        "fm_std": fm_std,
        **_diagnostics(summary),
        "summary_file": str(summary_file),
    }


def _metric_cell(mean: Optional[float], std: Optional[float], *, signed: bool = False) -> str:
    if mean is None:
        return "MISSING"
    sign = "+" if signed else ""
    return f"{mean:{sign}.2f} +/- {std or 0.0:.2f}"


def build_markdown(rows: list[Dict[str, Any]]) -> str:
    lines = [
        "# Post-task head alignment step sweep",
        "",
        "Protocol: Seq-CIFAR-100, `spectral_weighted`, `budget=50`, `epochs=20`, "
        "`replay_loss_scope=old`, `new_loss_scope=task`, frozen backbone, `R_cal=200`.",
        "",
        "| Backbone | Method | Avg Acc | BWT | FM | D | BWT_cal | Net crossing |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row.get("missing"):
            lines.append(
                f"| {row['backbone']} | {row['method']} | MISSING | MISSING | "
                "MISSING | MISSING | MISSING | MISSING |"
            )
            continue
        lines.append(
            f"| {row['backbone']} | {row['method']} | "
            f"{_metric_cell(row.get('avg'), row.get('avg_std'))} | "
            f"{_metric_cell(row.get('bwt'), row.get('bwt_std'), signed=True)} | "
            f"{_metric_cell(row.get('fm'), row.get('fm_std'))} | "
            f"{_fmt(row.get('D'), signed=True)} | "
            f"{_fmt(row.get('BWT_cal'), signed=True)} | "
            f"{_fmt(row.get('net_crossing'), signed=True)} |"
        )

    lines.extend([
        "",
        "Interpretation guide:",
        "",
        "- A useful method-level intervention should improve `Avg Acc` and reduce `FM`.",
        "- A diagnostic confirmation of diagonal underestimation should reduce `D` and net crossing.",
        "- Standard `BWT` is secondary because it can fall when the diagonal is no longer underestimated.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["convnext_tiny", "resnet50", "swin_t"],
    )
    parser.add_argument("--steps", nargs="+", type=int, default=[25, 50, 100, 200])
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=ROOT / "reports" / "runs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "sgfr-bwt-analysis" / "post_task_head_alignment_sweep.md",
    )
    args = parser.parse_args()

    rows: list[Dict[str, Any]] = []
    for backbone in args.backbones:
        rows.append(
            _row(
                backbone,
                "baseline",
                args.runs_root / f"sgfr_cifar100_{backbone}_spectral_weighted",
            )
        )
        for steps in args.steps:
            rows.append(
                _row(
                    backbone,
                    f"halign{steps}",
                    args.runs_root / f"sgfr_cifar100_{backbone}_spectral_weighted_halign{steps}",
                )
            )

    markdown = build_markdown(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(markdown, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
