"""Compute paired seed-level APHA deltas from saved result summaries."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy import stats
except Exception:  # pragma: no cover - report generation fallback
    stats = None


ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = ROOT / "reports" / "paired_apha_stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Comparison:
    method: str
    dataset: str
    baseline_path: str
    apha_path: str


COMPARISONS = [
    Comparison(
        "ER",
        "CIFAR-100",
        "reports/runs/er_cifar100_rcal200/er_cifar100_rcal200_results.json",
        "reports/runs/er_cifar100_rcal200/er_cifar100_rcal200_adapthalign100_gap10-35_results.json",
    ),
    Comparison(
        "ER",
        "CUB-200",
        "reports/runs/er_cub200_rcal200/er_cub200_rcal200_results.json",
        "reports/runs/er_cub200_rcal200/er_cub200_rcal200_adapthalign100_gap10-35_results.json",
    ),
    Comparison(
        "ER",
        "Stanford Cars",
        "reports/runs/er_stanford_cars_officialfolders_rcal200/er_stanford_cars_rcal200_results.json",
        "reports/runs/er_stanford_cars_officialfolders_rcal200/er_stanford_cars_rcal200_adapthalign100_gap10-35_results.json",
    ),
    Comparison(
        "ER",
        "LeafNet",
        "reports/runs/er_leafnet_imgnet_rcal200/er_leafnet_rcal200_results.json",
        "reports/runs/er_leafnet_imgnet_rcal200/er_leafnet_rcal200_adapthalign100_gap10-35_results.json",
    ),
    Comparison(
        "DER++",
        "CIFAR-100",
        "reports/runs/derpp_cifar100_diag/derpp_cifar100_rcal200_results.json",
        "reports/runs/derpp_cifar100_adapthalign100_gap10-35/derpp_cifar100_rcal200_adapthalign100_gap10-35_results.json",
    ),
    Comparison(
        "DER++",
        "CUB-200",
        "reports/runs/derpp_cub200_diag/derpp_cub200_rcal200_results.json",
        "reports/runs/derpp_cub200_adapthalign100_gap10-35/derpp_cub200_rcal200_adapthalign100_gap10-35_results.json",
    ),
    Comparison(
        "DER++",
        "Stanford Cars",
        "reports/runs/derpp_stanford_cars_officialfolders_diag_v2/derpp_stanford_cars_rcal200_results.json",
        "reports/runs/derpp_stanford_cars_officialfolders_adapthalign100_gap10-35/derpp_stanford_cars_rcal200_adapthalign100_gap10-35_results.json",
    ),
    Comparison(
        "DER++",
        "LeafNet",
        "reports/runs/derpp_leafnet_diag/derpp_leafnet_rcal200_results.json",
        "reports/runs/derpp_leafnet_imgnet_adapthalign100_gap10-35/derpp_leafnet_rcal200_adapthalign100_gap10-35_results.json",
    ),
]

METRICS = [
    ("avg_acc", "Avg Acc", "%", "higher"),
    ("mean_diagonal_gap", "Gap", "pp", "lower"),
    ("D", "D", "pp", "lower"),
    ("BWT_cal", "BWT_cal", "pp", "context"),
]


def load_summary(relative_path: str) -> dict[str, Any]:
    path = ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_key(run: dict[str, Any]) -> tuple[str, int]:
    seed = run.get("seed")
    if seed is not None:
        return ("seed", int(seed))
    run_id = run.get("run_id")
    if run_id is None:
        raise KeyError("Run has neither seed nor run_id")
    return ("run_id", int(run_id))


def runs_by_key(summary: dict[str, Any]) -> dict[tuple[str, int], dict[str, Any]]:
    runs = summary.get("all_results")
    if not isinstance(runs, list) or not runs:
        raise ValueError("Summary does not contain non-empty all_results")
    indexed = {run_key(run): run for run in runs}
    if len(indexed) != len(runs):
        raise ValueError("Duplicate run keys in all_results")
    return indexed


def paired_runs(
    baseline: dict[str, Any], apha: dict[str, Any]
) -> list[tuple[tuple[str, int], dict[str, Any], dict[str, Any]]]:
    baseline_runs = runs_by_key(baseline)
    apha_runs = runs_by_key(apha)
    keys = sorted(set(baseline_runs) & set(apha_runs), key=lambda item: item[1])
    if len(keys) < 2:
        raise ValueError(f"Need at least two paired runs, got {len(keys)}")
    return [(key, baseline_runs[key], apha_runs[key]) for key in keys]


def finite_float(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Non-finite value for {name}: {value}")
    return result


def paired_metric_values(
    pairs: list[tuple[tuple[str, int], dict[str, Any], dict[str, Any]]], metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    baseline_values = np.array(
        [finite_float(base[metric], metric) for _key, base, _apha in pairs], dtype=float
    )
    apha_values = np.array(
        [finite_float(apha[metric], metric) for _key, _base, apha in pairs], dtype=float
    )
    return baseline_values, apha_values, apha_values - baseline_values


def summarize_delta(delta: np.ndarray) -> dict[str, float | int | None]:
    n = int(delta.size)
    mean = float(np.mean(delta))
    sd = float(np.std(delta, ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    if stats is not None and n > 1:
        tcrit = float(stats.t.ppf(0.975, n - 1))
        t_stat, p_value = stats.ttest_1samp(delta, 0.0)
        p_value = float(p_value)
        t_stat = float(t_stat)
    else:
        tcrit = 1.96
        p_value = None
        t_stat = None
    ci_low = mean - tcrit * sem
    ci_high = mean + tcrit * sem
    dz = mean / sd if sd > 0 else math.inf if mean != 0 else 0.0
    return {
        "n": n,
        "mean_delta": mean,
        "sd_delta": sd,
        "sem_delta": sem,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "t_stat": t_stat,
        "p_value": p_value,
        "cohen_dz": float(dz),
    }


def fmt_float(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if math.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def fmt_p(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def improvement_direction(metric_key: str, mean_delta: float) -> str:
    direction = {key: better for key, _label, _unit, better in METRICS}[metric_key]
    if direction == "higher":
        return "improves" if mean_delta > 0 else "declines" if mean_delta < 0 else "unchanged"
    if direction == "lower":
        return "improves" if mean_delta < 0 else "declines" if mean_delta > 0 else "unchanged"
    return "context"


def build_results() -> dict[str, Any]:
    output: dict[str, Any] = {
        "description": "Paired seed-level APHA deltas. Delta is APHA minus baseline.",
        "comparisons": [],
    }
    for comparison in COMPARISONS:
        baseline = load_summary(comparison.baseline_path)
        apha = load_summary(comparison.apha_path)
        pairs = paired_runs(baseline, apha)
        pair_keys = [{"kind": key[0], "value": key[1]} for key, _base, _apha in pairs]
        metric_results = {}
        for metric_key, metric_label, unit, better in METRICS:
            baseline_values, apha_values, delta = paired_metric_values(pairs, metric_key)
            stats_summary = summarize_delta(delta)
            metric_results[metric_key] = {
                "label": metric_label,
                "unit": unit,
                "better": better,
                "baseline_values": baseline_values.tolist(),
                "apha_values": apha_values.tolist(),
                "deltas": delta.tolist(),
                "summary": stats_summary,
                "interpretation": improvement_direction(
                    metric_key, float(stats_summary["mean_delta"])
                ),
            }
        output["comparisons"].append(
            {
                "method": comparison.method,
                "dataset": comparison.dataset,
                "baseline_path": comparison.baseline_path,
                "apha_path": comparison.apha_path,
                "paired_keys": pair_keys,
                "metrics": metric_results,
            }
        )
    return output


def write_markdown(results: dict[str, Any]) -> Path:
    lines = [
        "# Paired APHA Seed-Level Statistics",
        "",
        "Delta is `APHA - baseline`. Positive Avg Acc means higher final accuracy. "
        "Negative Gap and D mean a smaller residual diagonal-underestimation effect.",
        "",
        "| Method | Dataset | Metric | Delta mean | 95% CI | p | dz | Direction |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for comparison in results["comparisons"]:
        for metric_key, metric in comparison["metrics"].items():
            summary = metric["summary"]
            unit = metric["unit"]
            mean_delta = float(summary["mean_delta"])
            ci_low = float(summary["ci95_low"])
            ci_high = float(summary["ci95_high"])
            unit_suffix = f" {unit}" if unit else ""
            lines.append(
                "| "
                + " | ".join(
                    [
                        comparison["method"],
                        comparison["dataset"],
                        metric["label"],
                        f"{fmt_float(mean_delta)}{unit_suffix}",
                        f"[{fmt_float(ci_low)}, {fmt_float(ci_high)}]{unit_suffix}",
                        fmt_p(summary["p_value"]),
                        fmt_float(summary["cohen_dz"]),
                        metric["interpretation"],
                    ]
                )
                + " |"
            )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- The paired key is `seed` when available, otherwise `run_id`.",
            "- p-values are two-sided paired t-tests over the five seed-level deltas.",
            "- These tests support the direction and uncertainty of APHA deltas; they do not make a state-of-the-art claim.",
        ]
    )
    path = OUT_DIR / "paired_apha_stats.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    results = build_results()
    json_path = OUT_DIR / "paired_apha_stats.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path = write_markdown(results)
    print(f"[OK] {json_path.relative_to(ROOT)}")
    print(f"[OK] {md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
