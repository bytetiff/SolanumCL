"""Plot trainable-replay WA/APHA comparison from saved summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "reports" / "plots" / "tr_wa"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("cifar100", "CIFAR-100"),
    ("cub200", "CUB-200"),
    ("stanford_cars", "Stanford Cars"),
    ("leafnet", "LeafNet"),
]

METHODS = [
    ("base", "ER"),
    ("wa", "ER+WA"),
    ("apha", "ER+APHA"),
]

SUMMARY_FILES = {
    ("cifar100", "base"): ROOT / "reports/runs/er_cifar100_rcal200/er_cifar100_rcal200_results.json",
    ("cifar100", "wa"): ROOT / "reports/runs/er_cifar100_wa_rcal200/er_cifar100_wa_rcal200_results.json",
    ("cifar100", "apha"): ROOT / "reports/runs/er_cifar100_rcal200/er_cifar100_rcal200_adapthalign100_gap10-35_results.json",
    ("cub200", "base"): ROOT / "reports/runs/er_cub200_rcal200/er_cub200_rcal200_results.json",
    ("cub200", "wa"): ROOT / "reports/runs/er_cub200_wa_rcal200/er_cub200_wa_rcal200_results.json",
    ("cub200", "apha"): ROOT / "reports/runs/er_cub200_rcal200/er_cub200_rcal200_adapthalign100_gap10-35_results.json",
    ("stanford_cars", "base"): ROOT / "reports/runs/er_stanford_cars_officialfolders_rcal200/er_stanford_cars_rcal200_results.json",
    ("stanford_cars", "wa"): ROOT / "reports/runs/er_stanford_cars_officialfolders_wa_rcal200/er_stanford_cars_wa_rcal200_results.json",
    ("stanford_cars", "apha"): ROOT / "reports/runs/er_stanford_cars_officialfolders_rcal200/er_stanford_cars_rcal200_adapthalign100_gap10-35_results.json",
    ("leafnet", "base"): ROOT / "reports/runs/er_leafnet_imgnet_rcal200/er_leafnet_rcal200_results.json",
    ("leafnet", "wa"): ROOT / "reports/runs/er_leafnet_imgnet_wa_rcal200/er_leafnet_wa_rcal200_results.json",
    ("leafnet", "apha"): ROOT / "reports/runs/er_leafnet_imgnet_rcal200/er_leafnet_rcal200_adapthalign100_gap10-35_results.json",
}

METRICS = [
    ("avg_acc", "Avg Acc", "%"),
    ("bwt", "BWT", "%"),
    ("fm", "FM", "%"),
    ("mean_diagonal_gap", "Gap", "pp"),
    ("D", "D", "pp"),
    ("BWT_cal", "BWT_cal", "pp"),
]

COLORS = {
    "base": "#6F7782",
    "wa": "#D9822B",
    "apha": "#2F6DB3",
}

HATCHES = {
    "base": "",
    "wa": "//",
    "apha": "",
}


def _mean_std(summary: dict, key: str) -> tuple[float | None, float | None]:
    value = summary.get(key)
    if isinstance(value, dict):
        return value.get("mean"), value.get("std")
    return value, None


def _load_rows() -> list[dict]:
    rows = []
    missing = []
    for dataset_key, dataset_label in DATASETS:
        for method_key, method_label in METHODS:
            path = SUMMARY_FILES[(dataset_key, method_key)]
            if not path.exists():
                missing.append(str(path.relative_to(ROOT)))
                continue
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)
            row = {
                "dataset": dataset_key,
                "dataset_label": dataset_label,
                "method": method_key,
                "method_label": method_label,
                "path": str(path.relative_to(ROOT)),
            }
            for metric_key, _metric_label, _unit in METRICS:
                mean, std = _mean_std(summary, metric_key)
                row[f"{metric_key}_mean"] = mean
                row[f"{metric_key}_std"] = std
            rows.append(row)
    if missing:
        raise FileNotFoundError("Missing result summaries:\n" + "\n".join(missing))
    return rows


def _value(rows: list[dict], dataset: str, method: str, metric: str, kind: str = "mean") -> float:
    for row in rows:
        if row["dataset"] == dataset and row["method"] == method:
            value = row[f"{metric}_{kind}"]
            return float("nan") if value is None else float(value)
    return float("nan")


def _write_tables(rows: list[dict]) -> None:
    csv_path = OUT / "tr_wa_summary.csv"
    fieldnames = ["dataset_label", "method_label"]
    for metric_key, _metric_label, _unit in METRICS:
        fieldnames.extend([f"{metric_key}_mean", f"{metric_key}_std"])
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    md_path = OUT / "tr_wa_summary.md"
    lines = [
        "# Trainable Replay WA Summary",
        "",
        "| Dataset | Method | Avg Acc | BWT | FM | Gap | D | BWT_cal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = [row["dataset_label"], row["method_label"]]
        for metric_key, _metric_label, _unit in METRICS:
            mean = row[f"{metric_key}_mean"]
            std = row[f"{metric_key}_std"]
            if mean is None:
                cells.append("")
            elif std is None:
                cells.append(f"{mean:.2f}")
            else:
                cells.append(f"{mean:.2f} +/- {std:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {csv_path.relative_to(ROOT)}")
    print(f"[OK] {md_path.relative_to(ROOT)}")


def _plot_metric_panel(rows: list[dict]) -> None:
    metric_layout = [
        ("avg_acc", "Avg Acc (%)"),
        ("bwt", "BWT (%)"),
        ("fm", "FM (%)"),
        ("mean_diagonal_gap", "Gap (pp)"),
    ]
    x = np.arange(len(DATASETS))
    width = 0.23
    offsets = {"base": -width, "wa": 0.0, "apha": width}

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True)
    axes = axes.ravel()
    for ax, (metric, ylabel) in zip(axes, metric_layout):
        for method_key, method_label in METHODS:
            means = [_value(rows, d, method_key, metric) for d, _ in DATASETS]
            stds = [_value(rows, d, method_key, metric, "std") for d, _ in DATASETS]
            ax.bar(
                x + offsets[method_key],
                means,
                width,
                label=method_label,
                color=COLORS[method_key],
                hatch=HATCHES[method_key],
                edgecolor="#222222",
                linewidth=0.7,
                yerr=stds,
                capsize=3,
                error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
                zorder=3,
            )
        ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=2)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _key, label in DATASETS], rotation=12, ha="right")

    axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.18))
    fig.tight_layout()
    path = OUT / "01_tr_wa_core_metrics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def _plot_diagnostic_panel(rows: list[dict]) -> None:
    metric_layout = [
        ("D", "D (pp)"),
        ("BWT_cal", "BWT_cal (pp)"),
    ]
    x = np.arange(len(DATASETS))
    width = 0.23
    offsets = {"base": -width, "wa": 0.0, "apha": width}

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, (metric, ylabel) in zip(axes, metric_layout):
        for method_key, method_label in METHODS:
            means = [_value(rows, d, method_key, metric) for d, _ in DATASETS]
            stds = [_value(rows, d, method_key, metric, "std") for d, _ in DATASETS]
            ax.bar(
                x + offsets[method_key],
                means,
                width,
                label=method_label,
                color=COLORS[method_key],
                hatch=HATCHES[method_key],
                edgecolor="#222222",
                linewidth=0.7,
                yerr=stds,
                capsize=3,
                error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
                zorder=3,
            )
        ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=2)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _key, label in DATASETS], rotation=12, ha="right")

    axes[0].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(1.05, 1.18))
    fig.tight_layout()
    path = OUT / "02_tr_wa_diagnostics.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def _plot_delta_panel(rows: list[dict]) -> None:
    metrics = [
        ("avg_acc", "Delta Avg Acc"),
        ("bwt", "Delta BWT"),
        ("mean_diagonal_gap", "Delta Gap"),
    ]
    comparison_methods = [("wa", "WA - ER"), ("apha", "APHA - ER")]
    x = np.arange(len(DATASETS))
    width = 0.32

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharex=True)
    for ax, (metric, ylabel) in zip(axes, metrics):
        for idx, (method_key, label) in enumerate(comparison_methods):
            deltas = [
                _value(rows, dataset_key, method_key, metric)
                - _value(rows, dataset_key, "base", metric)
                for dataset_key, _dataset_label in DATASETS
            ]
            ax.bar(
                x + (idx - 0.5) * width,
                deltas,
                width,
                label=label,
                color=COLORS[method_key],
                hatch=HATCHES[method_key],
                edgecolor="#222222",
                linewidth=0.7,
                zorder=3,
            )
            for xi, delta in zip(x + (idx - 0.5) * width, deltas):
                va = "bottom" if delta >= 0 else "top"
                ax.text(
                    xi,
                    delta + (0.4 if delta >= 0 else -0.4),
                    f"{delta:+.1f}",
                    ha="center",
                    va=va,
                    fontsize=8,
                )
        ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=2)
        ax.set_ylabel(f"{ylabel} (pp)")
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _key, label in DATASETS], rotation=18, ha="right")

    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    path = OUT / "03_tr_wa_delta_vs_er.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def _plot_gap_accuracy_scatter(rows: list[dict]) -> None:
    marker_by_method = {"base": "o", "wa": "s", "apha": "^"}
    dataset_colors = {
        "cifar100": "#4C78A8",
        "cub200": "#59A14F",
        "stanford_cars": "#E15759",
        "leafnet": "#B07AA1",
    }
    label_offsets = {
        ("cifar100", "base"): (0.8, 0.35),
        ("cifar100", "wa"): (0.8, -0.55),
        ("cifar100", "apha"): (0.8, 0.35),
        ("cub200", "base"): (0.8, -0.6),
        ("cub200", "wa"): (0.8, 0.2),
        ("cub200", "apha"): (0.8, 0.2),
        ("stanford_cars", "base"): (0.8, 0.25),
        ("stanford_cars", "wa"): (0.8, -0.55),
        ("stanford_cars", "apha"): (0.8, 0.25),
        ("leafnet", "base"): (0.8, -0.75),
        ("leafnet", "wa"): (0.8, 0.75),
        ("leafnet", "apha"): (0.8, -0.85),
    }

    fig, ax = plt.subplots(figsize=(7.3, 5.2))
    for dataset_key, dataset_label in DATASETS:
        xs = []
        ys = []
        for method_key, method_label in METHODS:
            gap = _value(rows, dataset_key, method_key, "mean_diagonal_gap")
            acc = _value(rows, dataset_key, method_key, "avg_acc")
            xs.append(gap)
            ys.append(acc)
            ax.scatter(
                gap,
                acc,
                s=85,
                marker=marker_by_method[method_key],
                color=dataset_colors[dataset_key],
                edgecolor="#222222",
                linewidth=0.7,
                zorder=4,
            )
            dx, dy = label_offsets.get((dataset_key, method_key), (0.7, 0.15))
            ax.text(gap + dx, acc + dy, method_label, fontsize=7.5)
        ax.plot(xs, ys, color=dataset_colors[dataset_key], linewidth=1.0, alpha=0.7, zorder=2)

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="#222222",
            markersize=8,
            label=label,
        )
        for key, label in DATASETS
        for color in [dataset_colors[key]]
    ]
    ax.legend(handles=handles, frameon=False, loc="best")
    ax.set_xlabel("Masked-global gap, pp")
    ax.set_ylabel("Avg Acc, %")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT / "04_tr_wa_gap_accuracy_scatter.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def main() -> None:
    rows = _load_rows()
    _write_tables(rows)
    _plot_metric_panel(rows)
    _plot_diagnostic_panel(rows)
    _plot_delta_panel(rows)
    _plot_gap_accuracy_scatter(rows)
    print(f"\nDone. Outputs: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
