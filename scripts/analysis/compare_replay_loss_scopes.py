from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNS_ROOT = ROOT / "reports" / "runs"
DEFAULT_OUTPUT = ROOT / "reports" / "sgfr-bwt-analysis" / "replay_loss_scope_detailed.md"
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


def resolve_source(runs_root: Path, spec: str) -> Path:
    path = Path(spec)
    if path.exists():
        return path
    return runs_root / spec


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
            runs = [
                run for run in obj["all_results"]
                if isinstance(run, dict) and run.get("R_matrix") is not None
            ]
        elif isinstance(obj, dict) and obj.get("R_matrix") is not None:
            runs = [obj]
        else:
            raise ValueError(f"cannot find run results in {source}")
    else:
        runs = []
        for file in sorted(source.glob("run_*_result.json")):
            obj = load_json(file)
            if isinstance(obj, dict) and obj.get("R_matrix") is not None:
                runs.append(obj)
    validate_homogeneous_runs(runs, source)
    if source.is_dir():
        validate_directory_summaries(source, runs)
    return runs


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def corr(xs: list[float], ys: list[float]) -> float | None:
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 2:
        return None
    x_vals = [x for x, _ in pairs]
    y_vals = [y for _, y in pairs]
    mx = mean(x_vals)
    my = mean(y_vals)
    vx = sum((x - mx) ** 2 for x in x_vals)
    vy = sum((y - my) ** 2 for y in y_vals)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in pairs) / math.sqrt(vx * vy)


def matrix(run: dict[str, Any]) -> list[list[float | None]]:
    return [[to_float(value) for value in row] for row in run["R_matrix"]]


def task_mean_from_dict(runs: list[dict[str, Any]], key: str, name: str) -> float | None:
    values = []
    for run in runs:
        raw = run.get(key)
        if isinstance(raw, dict):
            value = to_float(raw.get(name))
            if value is not None:
                values.append(value)
    return mean(values) if values else None


def summarize(label: str, path: Path) -> dict[str, Any]:
    runs = load_runs(path)
    names = runs[0]["task_names"]
    old_count = len(names) - 1
    matrices = [matrix(run) for run in runs]

    run_faa = []
    run_bwt = []
    run_first = []
    run_after = []
    run_old_diag = []
    run_old_final = []
    run_last_task = []
    run_calibrated_bwt = []
    for run, mat in zip(runs, matrices):
        final = [float(mat[row][len(names) - 1]) for row in range(len(names))]
        diag = [float(mat[row][row]) for row in range(len(names))]
        first = [float(mat[row][row + 1]) - diag[row] for row in range(old_count)]
        bwt = [final[row] - diag[row] for row in range(old_count)]
        after = [final[row] - float(mat[row][row + 1]) for row in range(old_count)]
        run_faa.append(mean(final))
        run_bwt.append(mean(bwt))
        run_first.append(mean(first))
        run_after.append(mean(after))
        run_old_diag.append(mean(diag[:old_count]))
        run_old_final.append(mean(final[:old_count]))
        run_last_task.append(final[-1])
        calibrated_bwt = to_float(run.get("calibrated_bwt"))
        if calibrated_bwt is not None:
            run_calibrated_bwt.append(calibrated_bwt)

    diag_by_task = []
    final_by_task = []
    first_by_task = []
    after_by_task = []
    bwt_by_task = []
    gap_by_task = []
    crossing_by_task = []
    margin_gain_by_task = []

    for row, name in enumerate(names):
        diag_vals = [float(mat[row][row]) for mat in matrices]
        final_vals = [float(mat[row][len(names) - 1]) for mat in matrices]
        diag_by_task.append(mean(diag_vals))
        final_by_task.append(mean(final_vals))
        gap_by_task.append(task_mean_from_dict(runs, "global_diagonal_gap", name))
        crossing_by_task.append(task_mean_from_dict(runs, "first_replay_margin_crossing", name))
        margin_gain_by_task.append(task_mean_from_dict(runs, "first_replay_margin_gain", name))
        if row < old_count:
            first_vals = [float(mat[row][row + 1]) - float(mat[row][row]) for mat in matrices]
            after_vals = [float(mat[row][len(names) - 1]) - float(mat[row][row + 1]) for mat in matrices]
            bwt_vals = [float(mat[row][len(names) - 1]) - float(mat[row][row]) for mat in matrices]
            first_by_task.append(mean(first_vals))
            after_by_task.append(mean(after_vals))
            bwt_by_task.append(mean(bwt_vals))

    return {
        "label": label,
        "path": str(path),
        "runs": len(runs),
        "new_loss_scope": runs[0].get("new_loss_scope", "task"),
        "names": names,
        "faa": mean(run_faa),
        "faa_std": sample_std(run_faa),
        "bwt": mean(run_bwt),
        "bwt_std": sample_std(run_bwt),
        "first": mean(run_first),
        "first_std": sample_std(run_first),
        "after": mean(run_after),
        "old_diag": mean(run_old_diag),
        "old_final": mean(run_old_final),
        "last_task": mean(run_last_task),
        "calibrated_bwt": mean(run_calibrated_bwt) if run_calibrated_bwt else None,
        "calibrated_bwt_std": sample_std(run_calibrated_bwt) if run_calibrated_bwt else None,
        "diag_by_task": diag_by_task,
        "final_by_task": final_by_task,
        "first_by_task": first_by_task,
        "after_by_task": after_by_task,
        "bwt_by_task": bwt_by_task,
        "gap_by_task": gap_by_task,
        "crossing_by_task": crossing_by_task,
        "margin_gain_by_task": margin_gain_by_task,
        "corr_gap_first": corr(gap_by_task[:old_count], first_by_task),
        "corr_crossing_first": corr(crossing_by_task[:old_count], first_by_task),
        "corr_margin_gain_first": corr(margin_gain_by_task[:old_count], first_by_task),
    }


def fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.2f}"


def render(summaries: list[dict[str, Any]]) -> str:
    names = summaries[0]["names"]
    old_count = len(names) - 1
    lines = ["# Сравнение режимов функции потерь повторения", ""]

    lines.append("## Источники")
    lines.append("")
    lines.append("| Режим | Источник |")
    lines.append("|---|---|")
    for summary in summaries:
        lines.append(f"| {summary['label']} | `{summary['path']}` |")
    lines.append("")

    lines.append("## Сводка")
    lines.append("")
    lines.append("| Режим | Запуски | FAA | BWT | Первый прирост | Последующее изменение |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for summary in summaries:
        lines.append(
            f"| {summary['label']} | {summary['runs']} | "
            f"{fmt(summary['faa'])} ± {fmt(summary['faa_std'])} | "
            f"{fmt(summary['bwt'])} ± {fmt(summary['bwt_std'])} | "
            f"{fmt(summary['first'])} ± {fmt(summary['first_std'])} | "
            f"{fmt(summary['after'])} |"
        )

    lines.append("")
    lines.append("## Источник изменения BWT")
    lines.append("")
    lines.append("| Режим | Средняя диагональ старых задач | Финальная точность старых задач | Последняя задача |")
    lines.append("|---|---:|---:|---:|")
    for summary in summaries:
        lines.append(
            f"| {summary['label']} | {fmt(summary['old_diag'])} | "
            f"{fmt(summary['old_final'])} | {fmt(summary['last_task'])} |"
        )

    if any(summary["calibrated_bwt"] is not None for summary in summaries):
        lines.append("")
        lines.append("## BWT после очищенной диагонали")
        lines.append("")
        lines.append("| Режим | BWT | BWT_cal | Разность |")
        lines.append("|---|---:|---:|---:|")
        for summary in summaries:
            bwt_cal = summary["calibrated_bwt"]
            diff = summary["bwt"] - bwt_cal if bwt_cal is not None else None
            lines.append(
                f"| {summary['label']} | {fmt(summary['bwt'])} | "
                f"{fmt(bwt_cal)} | {fmt(diff)} |"
            )

    lines.append("")
    lines.append("## Диагностические связи")
    lines.append("")
    lines.append("| Режим | corr(разрыв, первый прирост) | corr(переход границы, первый прирост) | corr(прирост отступа, первый прирост) |")
    lines.append("|---|---:|---:|---:|")
    for summary in summaries:
        lines.append(
            f"| {summary['label']} | {fmt(summary['corr_gap_first'])} | "
            f"{fmt(summary['corr_crossing_first'])} | {fmt(summary['corr_margin_gain_first'])} |"
        )

    lines.append("")
    lines.append("## Первый прирост по задачам")
    lines.append("")
    header = "| Задача | " + " | ".join(f"{summary['label']}" for summary in summaries) + " |"
    lines.append(header)
    lines.append("|---" + "|---:" * len(summaries) + "|")
    order = sorted(range(old_count), key=lambda row: summaries[-1]["first_by_task"][row], reverse=True)
    for row in order:
        values = " | ".join(fmt(summary["first_by_task"][row]) for summary in summaries)
        lines.append(f"| {names[row]} | {values} |")

    lines.append("")
    lines.append("## BWT по задачам")
    lines.append("")
    lines.append(header)
    lines.append("|---" + "|---:" * len(summaries) + "|")
    for row in order:
        values = " | ".join(fmt(summary["bwt_by_task"][row]) for summary in summaries)
        lines.append(f"| {names[row]} | {values} |")

    lines.append("")
    lines.append("## Переходы через границу решения")
    lines.append("")
    lines.append(header)
    lines.append("|---" + "|---:" * len(summaries) + "|")
    for row in order:
        values = " | ".join(fmt(summary["crossing_by_task"][row]) for summary in summaries)
        lines.append(f"| {names[row]} | {values} |")

    lines.append("")
    lines.append("## Интерпретация")
    lines.append("")
    task, old, seen = summaries[0], summaries[1], summaries[2]
    lines.append(
        "Режим `task` проверяет простое повторение внутри старой задачи. "
        "Режим `old` добавляет общую конкуренцию между старыми классами. "
        "Режим `seen` добавляет конкуренцию со всеми уже виденными классами."
    )
    lines.append("")
    lines.append(
        f"Переход от `task` к `old` меняет BWT на {old['bwt'] - task['bwt']:+.2f} "
        f"и первый прирост на {old['first'] - task['first']:+.2f}."
    )
    lines.append(
        f"Переход от `old` к `seen` меняет BWT на {seen['bwt'] - old['bwt']:+.2f} "
        f"и первый прирост на {seen['first'] - old['first']:+.2f}."
    )
    lines.append(
        f"При этом финальная точность старых задач у `old` и `seen` почти совпадает: "
        f"{old['old_final']:.2f} против {seen['old_final']:.2f}. "
        f"Рост BWT в `seen` в основном возникает из-за падения средней диагонали "
        f"старых задач с {old['old_diag']:.2f} до {seen['old_diag']:.2f}, а не из-за "
        f"дополнительного улучшения финального состояния старых задач."
    )
    lines.append("")
    lines.append(
        "Поэтому режим `old` является более чистым подтверждением механизма: он резко "
        "лучше `task`, но не раздувает BWT настолько сильно за счёт искусственно "
        "заниженной диагонали, как `seen`."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare SGFR replay loss scope ablations.")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--task", default="sgfr_leafnet_psize_imgnet_ae5000_diag_rlstask")
    parser.add_argument("--old", default="sgfr_leafnet_psize_imgnet_ae5000_diag")
    parser.add_argument("--seen", default="sgfr_leafnet_psize_imgnet_ae5000_diag_rlsseen")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    summaries = [
        summarize("task", resolve_source(args.runs_root, args.task)),
        summarize("old", resolve_source(args.runs_root, args.old)),
        summarize("seen", resolve_source(args.runs_root, args.seen)),
    ]
    report = render(summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
