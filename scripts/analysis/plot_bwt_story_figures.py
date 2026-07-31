from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OLD_SUMMARY = (
    ROOT
    / "reports"
    / "runs"
    / "sgfr_leafnet_psize_imgnet_ae5000_diag_rcal"
    / "sgfr_leafnet_psize_imgnet_rcal200_ae5000_results.json"
)
DEFAULT_SEEN_SUMMARY = (
    ROOT
    / "reports"
    / "runs"
    / "sgfr_leafnet_psize_imgnet_ae5000_diag_rcal"
    / "sgfr_leafnet_psize_imgnet_rlsseen_rcal200_ae5000_results.json"
)
DEFAULT_RUNS_ROOT = ROOT / "reports" / "runs"
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "sgfr-bwt-analysis" / "figures_story"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((value - m) ** 2 for value in values) / (len(values) - 1))


def load_summary_runs(path: Path) -> list[dict[str, Any]]:
    obj = load_json(path)
    if not isinstance(obj, dict) or not isinstance(obj.get("all_results"), list):
        raise ValueError(f"expected summary JSON with all_results: {path}")
    runs = [run for run in obj["all_results"] if isinstance(run, dict) and run.get("R_matrix")]
    if not runs:
        raise ValueError(f"no runs found in {path}")
    return runs


def load_raw_runs(path: Path) -> list[dict[str, Any]]:
    runs = []
    for run_path in sorted(path.glob("run_*_result.json")):
        obj = load_json(run_path)
        if isinstance(obj, dict) and obj.get("R_matrix") is not None:
            runs.append(obj)
    if not runs:
        raise ValueError(f"no run JSON files found in {path}")
    return runs


def dict_task_mean(runs: list[dict[str, Any]], key: str, task: str) -> float:
    values = []
    for run in runs:
        raw = run.get(key)
        if isinstance(raw, dict) and raw.get(task) is not None:
            values.append(float(raw[task]))
    if not values:
        raise ValueError(f"missing {key}[{task}]")
    return mean(values)


def summarize_calibrated(label: str, source: Path) -> dict[str, Any]:
    runs = load_summary_runs(source)
    names = list(runs[0]["task_names"])
    task_count = len(names)
    old_count = task_count - 1
    per_run_bwt = []
    per_run_cal_bwt = []
    for run in runs:
        matrix = run["R_matrix"]
        diag = [float(matrix[i][i]) for i in range(task_count)]
        final = [float(matrix[i][task_count - 1]) for i in range(task_count)]
        per_run_bwt.append(mean([final[i] - diag[i] for i in range(old_count)]))
        if run.get("calibrated_bwt") is None:
            raise ValueError(f"missing calibrated_bwt in {source}")
        per_run_cal_bwt.append(float(run["calibrated_bwt"]))

    diag_by_task = []
    cal_by_task = []
    final_by_task = []
    gain_by_task = []
    bwt_by_task = []
    for i, task in enumerate(names[:old_count]):
        diag_i = mean([float(run["R_matrix"][i][i]) for run in runs])
        final_i = mean([float(run["R_matrix"][i][task_count - 1]) for run in runs])
        cal_i = dict_task_mean(runs, "calibrated_diagonal", task)
        diag_by_task.append(diag_i)
        cal_by_task.append(cal_i)
        final_by_task.append(final_i)
        gain_by_task.append(cal_i - diag_i)
        bwt_by_task.append(final_i - diag_i)

    return {
        "label": label,
        "source": str(source),
        "source_name": source.name,
        "scope": runs[0].get("replay_loss_scope"),
        "runs": len(runs),
        "names": names[:old_count],
        "bwt": mean(per_run_bwt),
        "bwt_std": sample_std(per_run_bwt),
        "cal_bwt": mean(per_run_cal_bwt),
        "cal_bwt_std": sample_std(per_run_cal_bwt),
        "diag_component": mean(per_run_bwt) - mean(per_run_cal_bwt),
        "diag_mean": mean(diag_by_task),
        "cal_mean": mean(cal_by_task),
        "final_mean": mean(final_by_task),
        "diag_by_task": diag_by_task,
        "cal_by_task": cal_by_task,
        "final_by_task": final_by_task,
        "gain_by_task": gain_by_task,
        "bwt_by_task": bwt_by_task,
    }


def summarize_scope(label: str, source: Path) -> dict[str, Any]:
    runs = load_raw_runs(source)
    names = list(runs[0]["task_names"])
    task_count = len(names)
    old_count = task_count - 1
    bwt_values = []
    first_values = []
    diag_values = []
    final_values = []
    for run in runs:
        matrix = run["R_matrix"]
        diag = [float(matrix[i][i]) for i in range(task_count)]
        final = [float(matrix[i][task_count - 1]) for i in range(task_count)]
        bwt_values.append(mean([final[i] - diag[i] for i in range(old_count)]))
        first_values.append(mean([float(matrix[i][i + 1]) - diag[i] for i in range(old_count)]))
        diag_values.append(mean(diag[:old_count]))
        final_values.append(mean(final[:old_count]))
    return {
        "label": label,
        "source": str(source),
        "runs": len(runs),
        "bwt": mean(bwt_values),
        "bwt_std": sample_std(bwt_values),
        "first": mean(first_values),
        "diag_mean": mean(diag_values),
        "final_mean": mean(final_values),
    }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", dpi=190)
    plt.close(fig)


def annotate_bar(ax: plt.Axes, x: float, y: float, text: str) -> None:
    va = "bottom" if y >= 0 else "top"
    offset = 1.2 if y >= 0 else -1.2
    ax.text(x, y + offset, text, ha="center", va=va, fontsize=13, fontweight="bold")


def plot_before_after(old: dict[str, Any], seen: dict[str, Any], output_dir: Path) -> None:
    labels = ["old", "seen"]
    ordinary = [old["bwt"], seen["bwt"]]
    calibrated = [old["cal_bwt"], seen["cal_bwt"]]
    x = [0, 1]
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    ax.bar([v - width / 2 for v in x], ordinary, width=width, color="#4f6d7a", label="обычный BWT")
    ax.bar([v + width / 2 for v in x], calibrated, width=width, color="#5b8c5a", label="BWT после R_cal")
    ax.axhline(0, color="#222222", linewidth=1.2)
    for idx, value in enumerate(ordinary):
        annotate_bar(ax, idx - width / 2, value, f"{value:+.1f}")
    for idx, value in enumerate(calibrated):
        annotate_bar(ax, idx + width / 2, value, f"{value:+.1f}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("пункты точности")
    ax.set_title(
        "Обычный BWT большой, но после R_cal почти нулевой\n"
        "значит рост идёт от низкой стартовой диагонали R[i,i]",
        pad=16,
    )
    ax.set_ylim(min(-8, min(calibrated) - 4), max(ordinary) + 16)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=2)
    save(fig, output_dir, "story_01_bwt_before_after_rcal")


def plot_starting_point(old: dict[str, Any], seen: dict[str, Any], output_dir: Path) -> None:
    x = [0, 1, 2]
    labels = ["R[i,i]\nсразу после задачи", "R_cal[i,i]\nпосле настройки головы", "R[T-1,i]\nфинал"]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for summary, color, marker in [(old, "#4f6d7a", "o"), (seen, "#d9822b", "s")]:
        y = [summary["diag_mean"], summary["cal_mean"], summary["final_mean"]]
        ax.plot(x, y, color=color, linewidth=3, marker=marker, markersize=9, label=summary["label"])
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 2.2, f"{yi:.1f}", ha="center", color=color, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("средняя точность старых задач, %")
    ax.set_ylim(0, 100)
    ax.set_title(
        "R_cal почти сразу поднимает среднюю точность к финалу\n"
        "значит R[i,i] была плохой точкой отсчёта",
        pad=16,
    )
    ax.legend(frameon=False, loc="upper left")
    save(fig, output_dir, "story_02_starting_point_shift")


def plot_loss_scope(scopes: list[dict[str, Any]], output_dir: Path) -> None:
    labels = [summary["label"] for summary in scopes]
    x = list(range(len(labels)))
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.15]})
    ax = axes[0]
    values = [summary["bwt"] for summary in scopes]
    colors = ["#b54745", "#4f6d7a", "#d9822b"]
    ax.bar(x, values, color=colors, width=0.55)
    ax.axhline(0, color="#222222", linewidth=1.1)
    for xi, value in zip(x, values):
        annotate_bar(ax, xi, value, f"{value:+.1f}")
    ax.set_ylabel("BWT")
    ax.set_title("Абляция функции потерь: BWT растёт не одинаково")

    ax2 = axes[1]
    diag = [summary["diag_mean"] for summary in scopes]
    final = [summary["final_mean"] for summary in scopes]
    width = 0.34
    ax2.bar([xi - width / 2 for xi in x], diag, width=width, color="#b54745", label="средняя диагональ")
    ax2.bar([xi + width / 2 for xi in x], final, width=width, color="#5b8c5a", label="финал старых задач")
    for xi, value in zip(x, diag):
        ax2.text(xi - width / 2, value + 1.4, f"{value:.1f}", ha="center", fontsize=10)
    for xi, value in zip(x, final):
        ax2.text(xi + width / 2, value + 1.4, f"{value:.1f}", ha="center", fontsize=10)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("точность, %")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("У seen BWT выше потому, что диагональ ниже, а финал почти такой же")
    ax2.legend(frameon=False, loc="upper left")
    save(fig, output_dir, "story_03_replay_loss_scope")


def plot_top_tasks(old: dict[str, Any], output_dir: Path) -> None:
    order = sorted(range(len(old["names"])), key=lambda idx: old["gain_by_task"][idx], reverse=True)[:6]
    labels = [old["names"][idx] for idx in order]
    diag = [old["diag_by_task"][idx] for idx in order]
    cal = [old["cal_by_task"][idx] for idx in order]
    final = [old["final_by_task"][idx] for idx in order]
    x = list(range(len(labels)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.bar([xi - width for xi in x], diag, width=width, color="#b54745", label="R[i,i]")
    ax.bar(x, cal, width=width, color="#d9822b", label="R_cal[i,i]")
    ax.bar([xi + width for xi in x], final, width=width, color="#4f6d7a", label="R[T-1,i]")
    for xi, d, c in zip(x, diag, cal):
        ax.annotate(
            "",
            xy=(xi - 0.02, c),
            xytext=(xi - 0.22, d),
            arrowprops={"arrowstyle": "->", "color": "#333333", "linewidth": 1.2},
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("точность, %")
    ax.set_title("На задачах с большим скачком R_cal почти сразу догоняет финал")
    ax.legend(frameon=False, ncols=3, loc="upper right")
    save(fig, output_dir, "story_04_top_task_examples")


def draw_box(ax: plt.Axes, xy: tuple[float, float], text: str, color: str) -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        0.25,
        0.22,
        boxstyle="round,pad=0.025,rounding_size=0.02",
        linewidth=1.2,
        edgecolor="#333333",
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + 0.125, y + 0.11, text, ha="center", va="center", fontsize=11)


def draw_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, linewidth=1.5, color="#333333")
    )


def plot_logic_card(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    draw_box(ax, (0.04, 0.58), "обычный BWT\nсравнивает финал\nс R[i,i]", "#d7e1e8")
    draw_box(ax, (0.37, 0.58), "R[i,i] низкая:\nголова ещё плохо\nсогласована с классами", "#f1d6d0")
    draw_box(ax, (0.70, 0.58), "BWT становится\nбольшим из-за\nточки отсчёта", "#f4e0bf")
    draw_box(ax, (0.37, 0.18), "R_cal проверяет:\nчто будет после\nкороткой настройки", "#d7e8d2")
    draw_box(ax, (0.70, 0.18), "после R_cal\nостаточный BWT\nпочти нулевой", "#d7e8d2")
    draw_arrow(ax, (0.29, 0.69), (0.37, 0.69))
    draw_arrow(ax, (0.62, 0.69), (0.70, 0.69))
    draw_arrow(ax, (0.50, 0.58), (0.50, 0.40))
    draw_arrow(ax, (0.62, 0.29), (0.70, 0.29))
    ax.text(
        0.5,
        0.94,
        "Логика проверки: перенос или заниженная диагональ?",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
    )
    save(fig, output_dir, "story_05_logic_card")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create simplified BWT story figures for reports and Miro.")
    parser.add_argument("--old-summary", type=Path, default=DEFAULT_OLD_SUMMARY)
    parser.add_argument("--seen-summary", type=Path, default=DEFAULT_SEEN_SUMMARY)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--task-dir", default="sgfr_leafnet_psize_imgnet_ae5000_diag_rlstask")
    parser.add_argument("--old-dir", default="sgfr_leafnet_psize_imgnet_ae5000_diag")
    parser.add_argument("--seen-dir", default="sgfr_leafnet_psize_imgnet_ae5000_diag_rlsseen")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    setup_style()
    old = summarize_calibrated("old", args.old_summary)
    seen = summarize_calibrated("seen", args.seen_summary)
    scopes = [
        summarize_scope("task", args.runs_root / args.task_dir),
        summarize_scope("old", args.runs_root / args.old_dir),
        summarize_scope("seen", args.runs_root / args.seen_dir),
    ]
    plot_before_after(old, seen, args.output_dir)
    plot_starting_point(old, seen, args.output_dir)
    plot_loss_scope(scopes, args.output_dir)
    plot_top_tasks(old, args.output_dir)
    plot_logic_card(args.output_dir)
    print(f"wrote story figures to {args.output_dir}")
    print(f"old: BWT={old['bwt']:.2f}, BWT_cal={old['cal_bwt']:.2f}")
    print(f"seen: BWT={seen['bwt']:.2f}, BWT_cal={seen['cal_bwt']:.2f}")


if __name__ == "__main__":
    main()
