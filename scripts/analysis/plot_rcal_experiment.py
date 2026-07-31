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
DEFAULT_SUMMARY = (
    ROOT
    / "reports"
    / "runs"
    / "sgfr_leafnet_psize_imgnet_ae5000_diag_rcal"
    / "sgfr_leafnet_psize_imgnet_rcal200_ae5000_results.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "sgfr-bwt-analysis" / "figures"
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


def corr(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(ys) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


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
    if not runs:
        raise ValueError(f"no runs found in {source}")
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


def validate_directory_summaries(source: Path, raw_runs: list[dict[str, Any]]) -> None:
    raw_identity = run_identity(raw_runs[0])
    for summary_path in sorted(source.glob("*results.json")):
        obj = load_json(summary_path)
        if not isinstance(obj, dict) or not isinstance(obj.get("all_results"), list):
            continue
        summary_runs = [
            run for run in obj["all_results"]
            if isinstance(run, dict) and run.get("R_matrix") is not None
        ]
        if not summary_runs:
            continue
        validate_homogeneous_runs(summary_runs, summary_path)
        if run_identity(summary_runs[0]) != raw_identity:
            raise ValueError(
                f"{source} contains raw runs and summary {summary_path.name} "
                "from different protocols. Pass the exact summary JSON or use a clean directory."
            )


def load_runs(source: Path) -> list[dict[str, Any]]:
    if source.is_file():
        obj = load_json(source)
        if isinstance(obj, dict) and isinstance(obj.get("all_results"), list):
            runs = obj["all_results"]
        elif isinstance(obj, dict) and isinstance(obj.get("R_matrix"), list):
            runs = [obj]
        else:
            raise ValueError(f"cannot find runs in {source}")
    else:
        runs = []
        for file in sorted(source.glob("run_*_result.json")):
            obj = load_json(file)
            if isinstance(obj, dict) and obj.get("R_matrix") is not None:
                runs.append(obj)
    filtered = [run for run in runs if isinstance(run, dict) and run.get("R_matrix") is not None]
    validate_homogeneous_runs(filtered, source)
    if source.is_dir():
        validate_directory_summaries(source, filtered)
    return filtered


def dict_mean(runs: list[dict[str, Any]], key: str, task: str) -> float | None:
    values = []
    for run in runs:
        raw = run.get(key)
        if isinstance(raw, dict) and raw.get(task) is not None:
            values.append(float(raw[task]))
    return mean(values) if values else None


def summarize(runs: list[dict[str, Any]], source: Path, stem_prefix: str | None) -> dict[str, Any]:
    names = list(runs[0]["task_names"])
    task_count = len(names)
    old_count = task_count - 1
    scope = str(runs[0].get("replay_loss_scope") or "unknown")
    new_scope = str(runs[0].get("new_loss_scope") or "task")
    resolved_stem_prefix = stem_prefix if stem_prefix is not None else f"rcal_{scope}_"

    per_run_bwt = []
    per_run_cal_bwt = []
    for run in runs:
        matrix = run["R_matrix"]
        diag = [float(matrix[i][i]) for i in range(task_count)]
        final = [float(matrix[i][task_count - 1]) for i in range(task_count)]
        per_run_bwt.append(mean([final[i] - diag[i] for i in range(old_count)]))
        if run.get("calibrated_bwt") is not None:
            per_run_cal_bwt.append(float(run["calibrated_bwt"]))
        else:
            cal_values = []
            raw_cal = run.get("calibrated_diagonal", {})
            for i, task in enumerate(names[:old_count]):
                if isinstance(raw_cal, dict) and raw_cal.get(task) is not None:
                    cal_values.append(final[i] - float(raw_cal[task]))
            if cal_values:
                per_run_cal_bwt.append(mean(cal_values))
    if not per_run_cal_bwt:
        raise ValueError(
            f"R_cal fields are missing in {source}; run with diagonal calibration "
            "or pass a summary JSON that contains calibrated_bwt/calibrated_diagonal."
        )

    diag = []
    final = []
    first = []
    bwt = []
    rcal = []
    cal_gain = []
    gap = []
    crossing = []
    margin_gain = []
    for i, task in enumerate(names[:old_count]):
        diag_i = mean([float(run["R_matrix"][i][i]) for run in runs])
        first_i = mean([float(run["R_matrix"][i][i + 1]) - float(run["R_matrix"][i][i]) for run in runs])
        final_i = mean([float(run["R_matrix"][i][task_count - 1]) for run in runs])
        rcal_i = dict_mean(runs, "calibrated_diagonal", task)
        if rcal_i is None:
            raise ValueError(f"missing calibrated_diagonal for task {task} in {source}")
        diag.append(diag_i)
        final.append(final_i)
        first.append(first_i)
        bwt.append(final_i - diag_i)
        rcal.append(rcal_i)
        cal_gain.append(rcal_i - diag_i if rcal_i is not None else None)
        gap.append(dict_mean(runs, "global_diagonal_gap", task))
        crossing.append(dict_mean(runs, "first_replay_margin_crossing", task))
        margin_gain.append(dict_mean(runs, "first_replay_margin_gain", task))

    cal_bwt = mean(per_run_cal_bwt)
    ordinary_bwt = mean(per_run_bwt)
    return {
        "source": str(source),
        "source_name": source.name,
        "scope": scope,
        "new_scope": new_scope,
        "stem_prefix": resolved_stem_prefix,
        "names": names[:old_count],
        "runs": len(runs),
        "ordinary_bwt": ordinary_bwt,
        "ordinary_bwt_std": sample_std(per_run_bwt),
        "cal_bwt": cal_bwt,
        "cal_bwt_std": sample_std(per_run_cal_bwt),
        "diag_component": ordinary_bwt - cal_bwt,
        "diag": diag,
        "final": final,
        "first": first,
        "bwt": bwt,
        "rcal": rcal,
        "cal_gain": cal_gain,
        "gap": gap,
        "crossing": crossing,
        "margin_gain": margin_gain,
        "corr_gap_first": corr(
            [float(v) for v in gap if v is not None],
            [first[i] for i, v in enumerate(gap) if v is not None],
        ),
        "corr_cross_first": corr(
            [float(v) for v in crossing if v is not None],
            [first[i] for i, v in enumerate(crossing) if v is not None],
        ),
    }


def figure_stem(summary: dict[str, Any], base: str) -> str:
    return f"{summary['stem_prefix']}{base}"


def format_corr(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def add_source_note(fig: plt.Figure, summary: dict[str, Any]) -> None:
    fig.text(
        0.995,
        0.005,
        f"source: {summary['source_name']} | replay_scope={summary['scope']} | "
        f"new_scope={summary['new_scope']} | n={summary['runs']}",
        ha="right",
        va="bottom",
        fontsize=7,
        color="#666666",
    )


def save(fig: plt.Figure, output_dir: Path, stem: str, summary: dict[str, Any]) -> None:
    add_source_note(fig, summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", dpi=180)
    plt.close(fig)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_decomposition(summary: dict[str, Any], output_dir: Path) -> None:
    residual = summary["cal_bwt"]
    residual_text = f"- {abs(residual):.2f}" if residual < 0 else f"+ {residual:.2f}"
    labels = ["Обычный BWT", "Вклад заниженной\nдиагонали", "BWT после R_cal"]
    values = [
        summary["ordinary_bwt"],
        summary["diag_component"],
        summary["cal_bwt"],
    ]
    colors = ["#4f6d7a", "#d9822b", "#5b8c5a" if values[2] >= 0 else "#b54745"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bars = ax.bar(labels, values, color=colors, width=0.58)
    ax.axhline(0, color="#242424", linewidth=1)
    ax.set_ylabel("пункты точности")
    ax.set_title("Разложение положительного BWT после очистки диагонали")
    ax.text(
        0.5,
        0.94,
        (
            f"{summary['ordinary_bwt']:.2f} = "
            f"{summary['diag_component']:.2f} {residual_text}"
        ),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=12,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f4f1ea", "edgecolor": "#d9d2c3"},
    )
    for bar, value in zip(bars, values):
        va = "bottom" if value >= 0 else "top"
        offset = 1.0 if value >= 0 else -1.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:+.2f}",
            ha="center",
            va=va,
            fontsize=11,
        )
    ax.set_ylim(min(-8, min(values) - 4), max(values) + 15)
    save(fig, output_dir, figure_stem(summary, "bwt_decomposition"), summary)


def plot_per_task(summary: dict[str, Any], output_dir: Path) -> None:
    names = summary["names"]
    order = sorted(range(len(names)), key=lambda i: summary["bwt"][i], reverse=True)
    labels = [names[i] for i in order]
    diag = [summary["diag"][i] for i in order]
    rcal = [summary["rcal"][i] for i in order]
    final = [summary["final"][i] for i in order]

    fig, ax = plt.subplots(figsize=(12, 5.8))
    xs = list(range(len(labels)))
    width = 0.27
    ax.bar([x - width for x in xs], diag, width=width, label="обычная диагональ", color="#b54745")
    ax.bar(xs, rcal, width=width, label="очищенная диагональ R_cal", color="#d9822b")
    ax.bar([x + width for x in xs], final, width=width, label="финальная точность", color="#4f6d7a")
    ax.set_ylabel("точность, %")
    ax.set_ylim(0, 105)
    ax.set_title("Что меняет короткая повторная настройка головы")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=42, ha="right")
    ax.legend(ncols=3, loc="upper right", frameon=False)
    save(fig, output_dir, figure_stem(summary, "per_task_diagonal_final"), summary)


def plot_gap_scatter(summary: dict[str, Any], output_dir: Path) -> None:
    xs = [float(v) for v in summary["gap"] if v is not None]
    ys = [summary["first"][i] for i, v in enumerate(summary["gap"]) if v is not None]
    labels = [summary["names"][i] for i, v in enumerate(summary["gap"]) if v is not None]
    if len(xs) < 2 or summary["corr_gap_first"] is None:
        print("skip gap scatter: not enough diagnostic points")
        return

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ax.scatter(xs, ys, s=62, color="#4f6d7a", edgecolor="white", linewidth=0.8)
    lim = max(max(xs), max(ys)) + 6
    ax.plot([0, lim], [0, lim], color="#999999", linestyle="--", linewidth=1)
    ax.set_xlim(-3, lim)
    ax.set_ylim(min(-18, min(ys) - 4), lim)
    ax.set_xlabel("разрыв условной и общей диагонали")
    ax.set_ylabel("первый повторный прирост")
    ax.set_title(f"Заниженная диагональ предсказывает первый скачок, r={format_corr(summary['corr_gap_first'])}")
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    save(fig, output_dir, figure_stem(summary, "gap_vs_first_gain"), summary)


def plot_margin_scatter(summary: dict[str, Any], output_dir: Path) -> None:
    xs = [float(v) for v in summary["crossing"] if v is not None]
    ys = [summary["first"][i] for i, v in enumerate(summary["crossing"]) if v is not None]
    labels = [summary["names"][i] for i, v in enumerate(summary["crossing"]) if v is not None]
    if len(xs) < 2 or summary["corr_cross_first"] is None:
        print("skip margin scatter: not enough diagnostic points")
        return

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    ax.scatter(xs, ys, s=62, color="#5b8c5a", edgecolor="white", linewidth=0.8)
    lim = max(max(xs), max(ys)) + 6
    ax.plot([0, lim], [0, lim], color="#999999", linestyle="--", linewidth=1)
    ax.set_xlim(-3, lim)
    ax.set_ylim(min(-18, min(ys) - 4), lim)
    ax.set_xlabel("доля переходов через границу")
    ax.set_ylabel("первый повторный прирост")
    ax.set_title(f"Скачок точности связан с переходом через границу, r={format_corr(summary['corr_cross_first'])}")
    for x, y, label in zip(xs, ys, labels):
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    save(fig, output_dir, figure_stem(summary, "margin_crossing_vs_first_gain"), summary)


def draw_box(ax: plt.Axes, xy: tuple[float, float], text: str, color: str) -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        0.23,
        0.22,
        boxstyle="round,pad=0.025,rounding_size=0.018",
        linewidth=1.2,
        edgecolor="#3a3a3a",
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + 0.115, y + 0.11, text, ha="center", va="center", fontsize=10)


def draw_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.4,
            color="#333333",
        )
    )


def plot_scheme(summary: dict[str, Any], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.4, 4.8))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    draw_box(
        ax,
        (0.04, 0.56),
        "После задачи i\nобычная диагональ\nR[i,i]",
        "#f1d6d0",
    )
    draw_box(
        ax,
        (0.38, 0.56),
        "Короткая настройка\nголовы по буферу\nбез изменения признаков",
        "#f4e0bf",
    )
    draw_box(
        ax,
        (0.72, 0.56),
        "Очищенная диагональ\nR_cal[i,i]",
        "#d7e8d2",
    )
    draw_box(
        ax,
        (0.72, 0.16),
        "Финал обучения\nR[T-1,i]",
        "#d7e1e8",
    )

    draw_arrow(ax, (0.27, 0.67), (0.38, 0.67))
    draw_arrow(ax, (0.61, 0.67), (0.72, 0.67))
    draw_arrow(ax, (0.835, 0.56), (0.835, 0.38))

    ax.text(
        0.5,
        0.40,
        (
            "Проверка: обычный BWT сравнивает финал с заниженной диагональю.\n"
            "R_cal заменяет эту диагональ на точность после той же короткой настройки головы."
        ),
        ha="center",
        va="center",
        fontsize=11,
    )
    ax.text(
        0.5,
        0.08,
        (
            f"BWT = (R_cal - R_diag) + (R_final - R_cal) = "
            f"{summary['ordinary_bwt']:.2f} = {summary['diag_component']:.2f} "
            f"{'-' if summary['cal_bwt'] < 0 else '+'} {abs(summary['cal_bwt']):.2f}"
        ),
        ha="center",
        va="center",
        fontsize=12,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#cccccc"},
    )
    save(fig, output_dir, figure_stem(summary, "experiment_scheme"), summary)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot R_cal experiment diagnostics.")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--stem-prefix", default=None, help="Optional prefix for generated figure file names.")
    args = parser.parse_args()

    runs = load_runs(args.summary)
    summary = summarize(runs, args.summary, args.stem_prefix)
    setup_style()
    plot_decomposition(summary, args.output_dir)
    plot_per_task(summary, args.output_dir)
    plot_gap_scatter(summary, args.output_dir)
    plot_margin_scatter(summary, args.output_dir)
    plot_scheme(summary, args.output_dir)
    print(f"source={summary['source']}")
    print(f"scope={summary['scope']}")
    print(f"runs={summary['runs']}")
    print(f"BWT={summary['ordinary_bwt']:.3f} +/- {summary['ordinary_bwt_std']:.3f}")
    print(f"BWT_cal={summary['cal_bwt']:.3f} +/- {summary['cal_bwt_std']:.3f}")
    print(f"diagonal_component={summary['diag_component']:.3f}")
    print(f"wrote figures to {args.output_dir}")


if __name__ == "__main__":
    main()
