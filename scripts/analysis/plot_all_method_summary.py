"""Plot consolidated method comparison from saved result summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "reports" / "plots" / "all_methods"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("cifar100", "CIFAR-100"),
    ("cub200", "CUB-200"),
    ("stanford_cars", "Stanford Cars"),
    ("leafnet", "LeafNet"),
]

METHODS = [
    ("er", "ER", "head"),
    ("er_wa", "ER+WA", "head"),
    ("er_apha", "ER+APHA", "head"),
    ("derpp", "DER++", "head"),
    ("derpp_wa", "DER++ + WA", "head"),
    ("derpp_apha", "DER+++APHA", "head"),
    ("cecr", "CeCR", "head"),
    ("ncm", "NCM", "non_head"),
    ("fecam", "FeCAM", "non_head"),
    ("ranpac", "RanPAC", "non_head"),
]

SUMMARY_FILES = {
    ("cifar100", "er"): "reports/runs/er_cifar100_rcal200/er_cifar100_rcal200_results.json",
    ("cifar100", "er_wa"): "reports/runs/er_cifar100_wa_rcal200/er_cifar100_wa_rcal200_results.json",
    ("cifar100", "er_apha"): "reports/runs/er_cifar100_rcal200/er_cifar100_rcal200_adapthalign100_gap10-35_results.json",
    ("cifar100", "derpp"): "reports/runs/derpp_cifar100_diag/derpp_cifar100_rcal200_results.json",
    ("cifar100", "derpp_wa"): "reports/runs/derpp_cifar100_wa_rcal200/derpp_cifar100_wa_rcal200_results.json",
    ("cifar100", "derpp_apha"): "reports/runs/derpp_cifar100_adapthalign100_gap10-35/derpp_cifar100_rcal200_adapthalign100_gap10-35_results.json",
    ("cifar100", "cecr"): "reports/runs/cecr_cifar100_convnext_tiny/cecr_cifar100_rcal200_results.json",
    ("cifar100", "ncm"): "reports/runs/ncm_cifar100_convnext_tiny_cosine/ncm_cifar100_convnext_tiny_cosine_protoeval_results.json",
    ("cifar100", "fecam"): "reports/runs/fecam_cifar100_convnext_tiny/fecam_cifar100_results.json",
    ("cifar100", "ranpac"): "reports/runs/ranpac_cifar100_convnext_tiny_p4096/ranpac_cifar100_convnext_tiny_p4096_fixed_ridge1_relu_results.json",
    ("cub200", "er"): "reports/runs/er_cub200_rcal200/er_cub200_rcal200_results.json",
    ("cub200", "er_wa"): "reports/runs/er_cub200_wa_rcal200/er_cub200_wa_rcal200_results.json",
    ("cub200", "er_apha"): "reports/runs/er_cub200_rcal200/er_cub200_rcal200_adapthalign100_gap10-35_results.json",
    ("cub200", "derpp"): "reports/runs/derpp_cub200_diag/derpp_cub200_rcal200_results.json",
    ("cub200", "derpp_wa"): "reports/runs/derpp_cub200_wa_rcal200/derpp_cub200_wa_rcal200_results.json",
    ("cub200", "derpp_apha"): "reports/runs/derpp_cub200_adapthalign100_gap10-35/derpp_cub200_rcal200_adapthalign100_gap10-35_results.json",
    ("cub200", "ncm"): "reports/runs/ncm_cub200_convnext_tiny_cosine/ncm_cub200_convnext_tiny_cosine_results.json",
    ("cub200", "fecam"): "reports/runs/fecam_cub200_convnext_tiny/fecam_cub200_results.json",
    ("cub200", "ranpac"): "reports/runs/ranpac_cub200_convnext_tiny_p4096/ranpac_cub200_convnext_tiny_p4096_results.json",
    ("stanford_cars", "er"): "reports/runs/er_stanford_cars_officialfolders_rcal200/er_stanford_cars_rcal200_results.json",
    ("stanford_cars", "er_wa"): "reports/runs/er_stanford_cars_officialfolders_wa_rcal200/er_stanford_cars_wa_rcal200_results.json",
    ("stanford_cars", "er_apha"): "reports/runs/er_stanford_cars_officialfolders_rcal200/er_stanford_cars_rcal200_adapthalign100_gap10-35_results.json",
    ("stanford_cars", "derpp"): "reports/runs/derpp_stanford_cars_officialfolders_diag_v2/derpp_stanford_cars_rcal200_results.json",
    ("stanford_cars", "derpp_wa"): "reports/runs/derpp_stanford_cars_officialfolders_wa_rcal200/derpp_stanford_cars_wa_rcal200_results.json",
    ("stanford_cars", "derpp_apha"): "reports/runs/derpp_stanford_cars_officialfolders_adapthalign100_gap10-35/derpp_stanford_cars_rcal200_adapthalign100_gap10-35_results.json",
    ("stanford_cars", "ncm"): "reports/runs/ncm_stanford_cars_officialfolders_convnext_tiny_cosine/ncm_stanford_cars_convnext_tiny_cosine_results.json",
    ("stanford_cars", "fecam"): "reports/runs/fecam_stanford_cars_officialfolders_convnext_tiny/fecam_stanford_cars_results.json",
    ("stanford_cars", "ranpac"): "reports/runs/ranpac_stanford_cars_officialfolders_convnext_tiny_p4096/ranpac_stanford_cars_convnext_tiny_p4096_results.json",
    ("leafnet", "er"): "reports/runs/er_leafnet_imgnet_rcal200/er_leafnet_rcal200_results.json",
    ("leafnet", "er_wa"): "reports/runs/er_leafnet_imgnet_wa_rcal200/er_leafnet_wa_rcal200_results.json",
    ("leafnet", "er_apha"): "reports/runs/er_leafnet_imgnet_rcal200/er_leafnet_rcal200_adapthalign100_gap10-35_results.json",
    ("leafnet", "derpp"): "reports/runs/derpp_leafnet_diag/derpp_leafnet_rcal200_results.json",
    ("leafnet", "derpp_wa"): "reports/runs/derpp_leafnet_imgnet_wa_rcal200/derpp_leafnet_wa_rcal200_results.json",
    ("leafnet", "derpp_apha"): "reports/runs/derpp_leafnet_imgnet_adapthalign100_gap10-35/derpp_leafnet_rcal200_adapthalign100_gap10-35_results.json",
    ("leafnet", "ncm"): "reports/runs/ncm_leafnet_convnext_tiny_cosine/ncm_leafnet_convnext_tiny_cosine_results.json",
    ("leafnet", "fecam"): "reports/runs/fecam_leafnet_convnext_tiny_imgnet/fecam_leafnet_imgnet_results.json",
    ("leafnet", "ranpac"): "reports/runs/ranpac_leafnet_convnext_tiny_p4096/ranpac_leafnet_convnext_tiny_p4096_results.json",
}

METRICS = [
    ("avg_acc", "Avg Acc", "%"),
    ("bwt", "BWT", "%"),
    ("BWT_cal", "BWT_cal", "pp"),
    ("mean_diagonal_gap", "Gap", "pp"),
]

METHOD_COLORS = {
    "er": "#6F7782",
    "er_wa": "#D9822B",
    "er_apha": "#2F6DB3",
    "derpp": "#8E6C8A",
    "derpp_wa": "#9B7653",
    "derpp_apha": "#6A9C78",
    "cecr": "#B94E48",
    "ncm": "#7A7A7A",
    "fecam": "#4D908E",
    "ranpac": "#3B5BA5",
}

DATASET_COLORS = {
    "cifar100": "#4C78A8",
    "cub200": "#59A14F",
    "stanford_cars": "#E15759",
    "leafnet": "#B07AA1",
}


def _mean_std(summary: dict, key: str) -> tuple[float | None, float | None]:
    aliases = {
        "avg_acc": ("avg_acc", "avg_accuracy", "accuracy_mean"),
        "bwt": ("bwt",),
        "BWT_cal": ("BWT_cal",),
        "mean_diagonal_gap": ("mean_diagonal_gap", "gap", "Gap"),
    }
    for candidate in aliases.get(key, (key,)):
        value = summary.get(candidate)
        if value is None:
            continue
        if isinstance(value, dict):
            return value.get("mean"), value.get("std")
        return value, summary.get(f"{candidate}_std")
    metrics = summary.get("metrics")
    if isinstance(metrics, dict):
        return _mean_std(metrics, key)
    return None, None


def _format_value(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "n/a"
    if std is None:
        return f"{float(mean):.2f}"
    return f"{float(mean):.2f} +/- {float(std):.2f}"


def _load_rows() -> list[dict]:
    method_meta = {key: (label, family) for key, label, family in METHODS}
    dataset_meta = {key: label for key, label in DATASETS}
    rows: list[dict] = []
    missing: list[str] = []
    for dataset_key, dataset_label in DATASETS:
        for method_key, method_label, family in METHODS:
            rel_path = SUMMARY_FILES.get((dataset_key, method_key))
            if rel_path is None:
                continue
            path = ROOT / rel_path
            if not path.exists():
                missing.append(rel_path)
                continue
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)
            row = {
                "dataset": dataset_key,
                "dataset_label": dataset_label,
                "method": method_key,
                "method_label": method_meta[method_key][0],
                "family": family,
                "path": rel_path,
            }
            for metric_key, _metric_label, _unit in METRICS:
                mean, std = _mean_std(summary, metric_key)
                row[f"{metric_key}_mean"] = mean
                row[f"{metric_key}_std"] = std
            rows.append(row)
    if missing:
        raise FileNotFoundError("Missing summaries:\n" + "\n".join(missing))
    return rows


def _row(rows: list[dict], dataset: str, method: str) -> dict | None:
    for row in rows:
        if row["dataset"] == dataset and row["method"] == method:
            return row
    return None


def _value(rows: list[dict], dataset: str, method: str, metric: str) -> float:
    row = _row(rows, dataset, method)
    if row is None:
        return float("nan")
    value = row.get(f"{metric}_mean")
    return float("nan") if value is None else float(value)


def _values_for(rows: list[dict], dataset: str, methods: Iterable[str], metric: str) -> list[float]:
    return [_value(rows, dataset, method, metric) for method in methods]


def _write_tables(rows: list[dict]) -> None:
    fieldnames = ["dataset_label", "method_label", "family", "path"]
    for metric_key, _metric_label, _unit in METRICS:
        fieldnames.extend([f"{metric_key}_mean", f"{metric_key}_std"])

    csv_path = OUT / "all_methods_summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    md_path = OUT / "all_methods_summary.md"
    lines = [
        "# All Method Summary",
        "",
        "| Dataset | Method | Avg Acc | BWT | BWT_cal | Gap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = [row["dataset_label"], row["method_label"]]
        for metric_key, _metric_label, _unit in METRICS:
            cells.append(_format_value(row[f"{metric_key}_mean"], row[f"{metric_key}_std"]))
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {csv_path.relative_to(ROOT)}")
    print(f"[OK] {md_path.relative_to(ROOT)}")


def _plot_metric_heatmaps(rows: list[dict]) -> None:
    method_keys = [key for key, _label, _family in METHODS]
    method_labels = [label for _key, label, _family in METHODS]
    dataset_keys = [key for key, _label in DATASETS]
    dataset_labels = [label for _key, label in DATASETS]

    metric_cfg = [
        ("avg_acc", "Avg Acc (%)", "YlGnBu", None),
        ("bwt", "BWT (%)", "coolwarm", (-45, 45)),
        ("BWT_cal", "BWT_cal (pp)", "coolwarm", (-45, 45)),
        ("mean_diagonal_gap", "Gap (pp)", "YlOrRd", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), constrained_layout=True)
    for ax, (metric, title, cmap, limits) in zip(axes.ravel(), metric_cfg):
        data = np.array(
            [[_value(rows, dataset, method, metric) for dataset in dataset_keys] for method in method_keys],
            dtype=float,
        )
        vmin, vmax = limits if limits is not None else (np.nanmin(data), np.nanmax(data))
        image = ax.imshow(data, cmap=cmap, aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(dataset_labels)))
        ax.set_xticklabels(dataset_labels, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(method_labels)))
        ax.set_yticklabels(method_labels)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                value = data[i, j]
                text = "n/a" if np.isnan(value) else f"{value:.1f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=8, color="#111111")
        cbar = fig.colorbar(image, ax=ax, shrink=0.85)
        cbar.ax.tick_params(labelsize=8)
    path = OUT / "01_all_methods_metric_heatmaps.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def _plot_dataset_bars(rows: list[dict], metric: str, title: str, ylabel: str, filename: str) -> None:
    method_keys = [key for key, _label, _family in METHODS]
    method_labels = [label for _key, label, _family in METHODS]
    x = np.arange(len(method_keys))

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0), sharey=True)
    axes = axes.ravel()
    for ax, (dataset_key, dataset_label) in zip(axes, DATASETS):
        values = _values_for(rows, dataset_key, method_keys, metric)
        colors = [METHOD_COLORS[key] for key in method_keys]
        bars = ax.bar(x, values, color=colors, edgecolor="#222222", linewidth=0.7, zorder=3)
        for bar, value in zip(bars, values):
            if np.isnan(value):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + (0.6 if value >= 0 else -0.6),
                f"{value:.1f}",
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=7,
                rotation=90,
            )
        ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=2)
        ax.set_title(dataset_label)
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, rotation=35, ha="right")
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.75, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel(ylabel)
    axes[2].set_ylabel(ylabel)
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    path = OUT / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def _plot_bwt_calibration(rows: list[dict]) -> None:
    head_methods = [key for key, _label, family in METHODS if family == "head"]
    head_labels = {key: label for key, label, family in METHODS if family == "head"}
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex=True)
    axes = axes.ravel()
    for ax, (dataset_key, dataset_label) in zip(axes, DATASETS):
        available = [
            key
            for key in head_methods
            if not np.isnan(_value(rows, dataset_key, key, "bwt"))
            and not np.isnan(_value(rows, dataset_key, key, "BWT_cal"))
        ]
        y = np.arange(len(available))
        for idx, method_key in enumerate(available):
            bwt = _value(rows, dataset_key, method_key, "bwt")
            bwt_cal = _value(rows, dataset_key, method_key, "BWT_cal")
            ax.plot([bwt, bwt_cal], [idx, idx], color="#999999", linewidth=1.2, zorder=2)
            ax.scatter(bwt, idx, s=65, color="#6F7782", edgecolor="#222222", zorder=3, label="BWT" if idx == 0 else None)
            ax.scatter(bwt_cal, idx, s=65, color="#2F6DB3", edgecolor="#222222", zorder=3, label="BWT_cal" if idx == 0 else None)
        ax.axvline(0, color="#555555", linewidth=0.8, linestyle="--", zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([head_labels[key] for key in available])
        ax.set_title(dataset_label)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.75)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(frameon=False, loc="best")
    axes[2].set_xlabel("BWT / BWT_cal")
    axes[3].set_xlabel("BWT / BWT_cal")
    fig.tight_layout()
    path = OUT / "04_head_methods_bwt_vs_bwtcal.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def _plot_accuracy_gap_scatter(rows: list[dict]) -> None:
    marker_by_family = {"head": "o", "non_head": "^"}
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    for row in rows:
        acc = row["avg_acc_mean"]
        gap = row["mean_diagonal_gap_mean"]
        if acc is None or gap is None:
            continue
        dataset_key = row["dataset"]
        family = row["family"]
        ax.scatter(
            float(gap),
            float(acc),
            s=75,
            color=DATASET_COLORS[dataset_key],
            marker=marker_by_family[family],
            alpha=0.9,
            edgecolor="#222222",
            linewidth=0.7,
            zorder=3,
        )
    dataset_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=DATASET_COLORS[key],
            markeredgecolor="#222222",
            markersize=8,
            label=label,
        )
        for key, label in DATASETS
    ]
    family_handles = [
        plt.Line2D([0], [0], marker="o", color="#222222", linestyle="none", label="Head method"),
        plt.Line2D([0], [0], marker="^", color="#222222", linestyle="none", label="Non-head baseline"),
    ]
    leg1 = ax.legend(handles=dataset_handles, frameon=False, loc="lower right")
    ax.add_artist(leg1)
    ax.legend(handles=family_handles, frameon=False, loc="lower center")
    ax.set_xlabel("Gap, pp")
    ax.set_ylabel("Avg Acc, %")
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = OUT / "05_accuracy_gap_scatter.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(ROOT)}")


def main() -> None:
    rows = _load_rows()
    _write_tables(rows)
    _plot_metric_heatmaps(rows)
    _plot_dataset_bars(rows, "avg_acc", "Average accuracy by method", "Avg Acc, %", "02_avg_acc_by_dataset.png")
    _plot_dataset_bars(rows, "mean_diagonal_gap", "Masked-global gap by method", "Gap, pp", "03_gap_by_dataset.png")
    _plot_bwt_calibration(rows)
    _plot_accuracy_gap_scatter(rows)
    print(f"\nDone. Outputs: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
