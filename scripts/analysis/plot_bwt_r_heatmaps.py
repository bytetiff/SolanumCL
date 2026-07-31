from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "sgfr-bwt-analysis" / "heatmaps"


@dataclass(frozen=True)
class HeatmapSource:
    key: str
    dataset: str
    mode: str
    label: str
    path: Path


DEFAULT_SOURCES = [
    HeatmapSource(
        key="leafnet_task",
        dataset="LeafNet",
        mode="task",
        label="LeafNet, потеря повторения: task",
        path=ROOT
        / "reports"
        / "runs"
        / "sgfr_leafnet_psize_imgnet_ae5000_diag_rlstask"
        / "sgfr_leafnet_psize_imgnet_rlstask_ae5000_results.json",
    ),
    HeatmapSource(
        key="leafnet_old",
        dataset="LeafNet",
        mode="old",
        label="LeafNet, потеря повторения: old",
        path=ROOT
        / "reports"
        / "runs"
        / "sgfr_leafnet_psize_imgnet_ae5000_diag_rcal"
        / "sgfr_leafnet_psize_imgnet_rcal200_ae5000_results.json",
    ),
    HeatmapSource(
        key="leafnet_seen",
        dataset="LeafNet",
        mode="seen",
        label="LeafNet, потеря повторения: seen",
        path=ROOT
        / "reports"
        / "runs"
        / "sgfr_leafnet_psize_imgnet_ae5000_diag_rcal"
        / "sgfr_leafnet_psize_imgnet_rlsseen_rcal200_ae5000_results.json",
    ),
    HeatmapSource(
        key="cifar100_task",
        dataset="CIFAR-100",
        mode="task",
        label="CIFAR-100, потеря повторения: task",
        path=ROOT
        / "reports"
        / "runs"
        / "sgfr_cifar100_rcal_task"
        / "sgfr_cifar100_rlstask_rcal200_results.json",
    ),
    HeatmapSource(
        key="cifar100_old",
        dataset="CIFAR-100",
        mode="old",
        label="CIFAR-100, потеря повторения: old",
        path=ROOT
        / "reports"
        / "runs"
        / "sgfr_cifar100_rcal_old"
        / "sgfr_cifar100_rcal200_results.json",
    ),
    HeatmapSource(
        key="cifar100_seen",
        dataset="CIFAR-100",
        mode="seen",
        label="CIFAR-100, потеря повторения: seen",
        path=ROOT
        / "reports"
        / "runs"
        / "sgfr_cifar100_rcal_seen"
        / "sgfr_cifar100_rlsseen_rcal200_results.json",
    ),
]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


RUN_IDENTITY_KEYS = (
    "replay_loss_scope",
    "new_loss_scope",
    "calibrate_diagonal",
    "calibration_steps",
    "budget",
    "budget_mode",
    "replay_ratio",
    "lambda_replay",
    "adaptive_epochs",
    "target_steps",
)
RUN_FLAG_KEYS = (
    "strategy",
    "adaptive_kstar",
    "proj_geom",
    "weighted_replay",
    "spectral_proj",
)


def run_identity(run: dict[str, Any]) -> tuple[Any, ...]:
    fingerprint = run.get("protocol_fingerprint")
    if fingerprint:
        return ("protocol_fingerprint", fingerprint)
    flags = run.get("sgfr_a_flags")
    if not isinstance(flags, dict):
        flags = {}
    return tuple(run.get(key) for key in RUN_IDENTITY_KEYS) + tuple(
        flags.get(key) for key in RUN_FLAG_KEYS
    )


def validate_homogeneous_runs(runs: list[dict[str, Any]], source: Path) -> None:
    first = run_identity(runs[0])
    mismatches = [
        (idx + 1, run.get("run_id"))
        for idx, run in enumerate(runs)
        if run_identity(run) != first
    ]
    if mismatches:
        detail = ", ".join(f"index={idx} run_id={run_id}" for idx, run_id in mismatches[:5])
        raise ValueError(
            f"mixed run protocols in {source}; first mismatch(es): {detail}. "
            "Use a clean run directory or pass an explicit summary JSON with all_results."
        )


def load_runs(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        obj = load_json(path)
        if isinstance(obj, dict) and isinstance(obj.get("all_results"), list):
            runs = obj["all_results"]
        elif isinstance(obj, dict) and isinstance(obj.get("R_matrix"), list):
            runs = [obj]
        else:
            raise ValueError(f"cannot find R_matrix/all_results in {path}")
    else:
        runs = []
        for run_path in sorted(path.glob("run_*_result.json")):
            obj = load_json(run_path)
            if isinstance(obj, dict) and isinstance(obj.get("R_matrix"), list):
                runs.append(obj)

    filtered = [run for run in runs if isinstance(run, dict) and run.get("R_matrix")]
    if not filtered:
        raise ValueError(f"no runs with R_matrix found in {path}")
    validate_homogeneous_runs(filtered, path)
    return filtered


def as_float_matrix(raw: list[list[Any]]) -> np.ndarray:
    rows: list[list[float]] = []
    for row in raw:
        converted = []
        for value in row:
            if value is None or value == "":
                converted.append(np.nan)
            else:
                converted.append(float(value))
        rows.append(converted)
    return np.array(rows, dtype=float)


def mean_matrix(runs: list[dict[str, Any]]) -> np.ndarray:
    matrices = [as_float_matrix(run["R_matrix"]) for run in runs]
    shape = matrices[0].shape
    if any(matrix.shape != shape for matrix in matrices):
        raise ValueError("R_matrix shapes differ across runs")
    stacked = np.stack(matrices, axis=0)
    valid_counts = np.sum(~np.isnan(stacked), axis=0)
    summed = np.nansum(stacked, axis=0)
    return np.divide(
        summed,
        valid_counts,
        out=np.full(shape, np.nan, dtype=float),
        where=valid_counts > 0,
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((value - m) ** 2 for value in values) / (len(values) - 1))


def compute_run_bwt(run: dict[str, Any]) -> float:
    matrix = as_float_matrix(run["R_matrix"])
    task_count = matrix.shape[0]
    values = [matrix[i, task_count - 1] - matrix[i, i] for i in range(task_count - 1)]
    return float(np.nanmean(values))


def compute_run_first_gain(run: dict[str, Any]) -> float:
    matrix = as_float_matrix(run["R_matrix"])
    task_count = matrix.shape[0]
    values = [matrix[i, i + 1] - matrix[i, i] for i in range(task_count - 1)]
    return float(np.nanmean(values))


def make_cmap() -> LinearSegmentedColormap:
    colors = ["#f4f1eb", "#f5d58a", "#e08d3c", "#b94835", "#5d1f2e"]
    cmap = LinearSegmentedColormap.from_list("warm_accuracy", colors, N=256)
    cmap.set_bad("#eceff1")
    return cmap


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def short_task_names(names: list[str]) -> list[str]:
    replacements = {
        "Sugarcane": "Sugar",
        "OtherBig": "OtherBig",
    }
    return [replacements.get(name, name) for name in names]


def add_heatmap(
    ax: plt.Axes,
    matrix: np.ndarray,
    task_names: list[str],
    title: str,
    subtitle: str,
    show_ylabels: bool = True,
    annotate: bool = True,
) -> Any:
    task_count = matrix.shape[0]
    plot_matrix = matrix.copy()
    for task_idx in range(task_count):
        plot_matrix[task_idx, :task_idx] = np.nan

    im = ax.imshow(
        plot_matrix,
        cmap=make_cmap(),
        vmin=0,
        vmax=100,
        aspect="equal",
        interpolation="nearest",
    )

    ax.set_xticks(range(task_count))
    ax.set_yticks(range(task_count))
    ax.set_xticklabels(short_task_names(task_names), rotation=45, ha="right", fontsize=8)
    if show_ylabels:
        ax.set_yticklabels(short_task_names(task_names), fontsize=8)
    else:
        ax.set_yticklabels([])

    ax.set_xlabel("После обучения задачи t", fontsize=10)
    if show_ylabels:
        ax.set_ylabel("Оцениваемая задача i", fontsize=10)

    ax.set_xticks(np.arange(-0.5, task_count, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, task_count, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(axis="both", length=0)

    for idx in range(task_count):
        ax.add_patch(
            Rectangle(
                (idx - 0.5, idx - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#111827",
                linewidth=1.5,
                zorder=4,
            )
        )
        ax.add_patch(
            Rectangle(
                (task_count - 1.5, idx - 0.5),
                1,
                1,
                fill=False,
                edgecolor="#2563eb",
                linewidth=1.4,
                zorder=4,
            )
        )
        if idx < task_count - 1:
            ax.add_patch(
                Rectangle(
                    (idx + 0.5, idx - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#f97316",
                    linewidth=1.4,
                    zorder=4,
                )
            )

    if annotate:
        for row in range(task_count):
            for col in range(row, task_count):
                value = plot_matrix[row, col]
                if np.isnan(value):
                    continue
                color = "white" if value >= 68 else "#111827"
                ax.text(
                    col,
                    row,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color=color,
                    fontweight="bold" if col == row or col == task_count - 1 else "normal",
                )

    ax.set_title(f"{title}\n{subtitle}", fontsize=12, fontweight="bold", pad=10)
    return im


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=260, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def summarize_source(source: HeatmapSource) -> dict[str, Any]:
    runs = load_runs(source.path)
    names = list(runs[0]["task_names"])
    matrix = mean_matrix(runs)
    bwt_values = [compute_run_bwt(run) for run in runs]
    first_values = [compute_run_first_gain(run) for run in runs]
    bwt = mean(bwt_values)
    first_gain = mean(first_values)
    return {
        "source": source,
        "runs": runs,
        "task_names": names,
        "matrix": matrix,
        "bwt": bwt,
        "bwt_std": std(bwt_values),
        "first_gain": first_gain,
        "first_gain_std": std(first_values),
    }


def plot_single(summary: dict[str, Any], output_dir: Path) -> None:
    source: HeatmapSource = summary["source"]
    task_count = len(summary["task_names"])
    width = max(8.5, task_count * 0.72)
    height = max(7.0, task_count * 0.62)
    fig, ax = plt.subplots(figsize=(width, height))
    subtitle = (
        f"Среднее по n={len(summary['runs'])}; "
        f"BWT={summary['bwt']:+.2f}±{summary['bwt_std']:.2f}; "
        f"первый прирост={summary['first_gain']:+.2f}"
    )
    im = add_heatmap(
        ax,
        summary["matrix"],
        summary["task_names"],
        source.label,
        subtitle,
        show_ylabels=True,
        annotate=True,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.035)
    cbar.set_label("Точность, %")
    fig.text(
        0.5,
        -0.01,
        "Чёрная рамка: диагональ R[i,i]. Оранжевая рамка: первое повторение R[i,i+1]. "
        "Синяя рамка: финальная точность R[i,T-1].",
        ha="center",
        fontsize=10,
        color="#374151",
    )
    save_figure(fig, output_dir, source.key)


def plot_dataset_grid(summaries: list[dict[str, Any]], dataset: str, output_dir: Path) -> None:
    selected = [summary for summary in summaries if summary["source"].dataset == dataset]
    if not selected:
        return
    task_count = len(selected[0]["task_names"])
    fig_width = max(20.0, len(selected) * task_count * 0.62)
    fig_height = max(6.2, task_count * 0.50)
    fig, axes = plt.subplots(1, len(selected), figsize=(fig_width, fig_height), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.91, top=0.80, bottom=0.20, wspace=0.34)
    last_im = None
    for idx, summary in enumerate(selected):
        source: HeatmapSource = summary["source"]
        subtitle = (
            f"n={len(summary['runs'])}, BWT={summary['bwt']:+.2f}\n"
            f"первый прирост={summary['first_gain']:+.2f}"
        )
        last_im = add_heatmap(
            axes[0][idx],
            summary["matrix"],
            summary["task_names"],
            source.mode,
            subtitle,
            show_ylabels=idx == 0,
            annotate=task_count <= 14,
        )
    assert last_im is not None
    cbar = fig.colorbar(last_im, ax=list(axes.flat), fraction=0.018, pad=0.018)
    cbar.set_label("Точность, %")
    fig.suptitle(
        f"{dataset}: средние матрицы R по режимам функции потерь повторения",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        -0.02,
        "Строка: оцениваемая задача i. Столбец: момент после обучения задачи t. "
        "Чёрная рамка: R[i,i], оранжевая: R[i,i+1], синяя: R[i,T-1].",
        ha="center",
        fontsize=10,
        color="#374151",
    )
    stem = f"{dataset.lower().replace('-', '').replace(' ', '_')}_r_matrix_grid"
    save_figure(fig, output_dir, stem)


def write_index(summaries: list[dict[str, Any]], output_dir: Path) -> None:
    rows = []
    for summary in summaries:
        source: HeatmapSource = summary["source"]
        rows.append(
            "| {dataset} | `{mode}` | {runs} | {bwt:+.2f} ± {bwt_std:.2f} | "
            "{first:+.2f} ± {first_std:.2f} | `{png}` |".format(
                dataset=source.dataset,
                mode=source.mode,
                runs=len(summary["runs"]),
                bwt=summary["bwt"],
                bwt_std=summary["bwt_std"],
                first=summary["first_gain"],
                first_std=summary["first_gain_std"],
                png=f"heatmaps/{source.key}.png",
            )
        )

    text = "\n".join(
        [
            "# Тепловые карты матриц R",
            "",
            "Матрицы построены по полю `R_matrix` из JSON запусков. Строка матрицы это оцениваемая задача `i`, столбец это момент после завершения обучения задачи `t`.",
            "",
        "Чёрная рамка отмечает диагональ `R[i,i]`. Оранжевая рамка отмечает первый шаг повторного обучения `R[i,i+1]`. Синяя рамка отмечает финальную точность `R[i,T-1]`, которая входит в BWT.",
            "",
            "| Набор | Режим | Запуски | BWT | Первый прирост | Файл |",
            "|---|---:|---:|---:|---:|---|",
            *rows,
            "",
            "Сравнительные панели:",
            "",
            "`heatmaps/leafnet_r_matrix_grid.png`",
            "",
            "`heatmaps/cifar100_r_matrix_grid.png`",
            "",
        ]
    )
    (output_dir.parent / "r_matrix_heatmaps.md").write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot BWT R-matrix heatmaps.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for PNG/SVG outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_style()
    summaries = [summarize_source(source) for source in DEFAULT_SOURCES if source.path.exists()]
    if not summaries:
        raise SystemExit("no configured sources exist")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for summary in summaries:
        plot_single(summary, args.output_dir)
    plot_dataset_grid(summaries, "LeafNet", args.output_dir)
    plot_dataset_grid(summaries, "CIFAR-100", args.output_dir)
    write_index(summaries, args.output_dir)
    print(f"wrote {len(summaries)} heatmaps to {args.output_dir}")
    print(f"wrote {args.output_dir.parent / 'r_matrix_heatmaps.md'}")


if __name__ == "__main__":
    main()
