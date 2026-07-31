from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNS_ROOT = ROOT / "artifacts" / "sgfr-icdm2026-artifact" / "reports" / "runs"
DEFAULT_OUTPUT = ROOT / "reports" / "sgfr-bwt-analysis" / "mechanism_metrics.md"
METHOD_LABELS = {
    "sgfr_leafnet_psize_imgnet_ae5000": "SGFR",
    "naiveft_leafnet_e10_imgnet": "Naive FT",
    "ease_leafnet_b64_imgnet": "EASE",
    "derpp_leafnet_imgnet": "DER++",
    "gacl_leafnet_r1.0_imgnet": "GACL",
    "fecam_leafnet_imgnet": "FeCAM",
}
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
        (idx + 1, run.get("run_id"), run_identity(run))
        for idx, run in enumerate(runs)
        if run_identity(run) != first
    ]
    if mismatches:
        detail = ", ".join(
            f"index={idx} run_id={run_id}" for idx, run_id, _ in mismatches[:5]
        )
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


def load_run_jsons(source: Path) -> list[dict[str, Any]]:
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
        runs = [
            obj
            for obj in (load_json(p) for p in sorted(source.glob("run_*_result.json")))
            if isinstance(obj, dict) and "run_id" in obj and obj.get("R_matrix") is not None
        ]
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


def normalize_matrix(raw: list[list[Any]]) -> list[list[float | None]]:
    matrix = [[to_float(value) for value in row] for row in raw]
    if not matrix or any(len(row) != len(matrix) for row in matrix):
        raise ValueError("expected a square R matrix")
    return matrix


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sample_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((value - m) ** 2 for value in values) / (len(values) - 1))


def corr(xs: list[float], ys: list[float]) -> float:
    mx, my = mean(xs), mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def matrix_cell_mean(matrices: list[list[list[float | None]]], row: int, col: int) -> float:
    values = [matrix[row][col] for matrix in matrices if matrix[row][col] is not None]
    if not values:
        raise ValueError(f"missing R[{row},{col}]")
    return mean([float(value) for value in values])


def optional_task_means(runs: list[dict[str, Any]], key: str, names: list[str]) -> list[float | None]:
    result: list[float | None] = []
    for name in names:
        values = []
        for run in runs:
            raw = run.get(key)
            if not isinstance(raw, dict):
                continue
            value = to_float(raw.get(name))
            if value is not None:
                values.append(value)
        result.append(mean(values) if values else None)
    return result


def optional_corr(xs: list[float | None], ys: list[float]) -> float | None:
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None]
    if len(pairs) < 2:
        return None
    return corr([float(x) for x, _ in pairs], [float(y) for _, y in pairs])


def method_summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    matrices = [normalize_matrix(run["R_matrix"]) for run in runs]
    names = runs[0].get("task_names") or [f"task_{i:02d}" for i in range(len(matrices[0]))]
    class_counts = [len(ids) for ids in runs[0].get("task_class_ids", [])]
    task_count = len(names)
    old_count = task_count - 1

    mean_r = [
        [matrix_cell_mean(matrices, row, col) if col >= row else None for col in range(task_count)]
        for row in range(task_count)
    ]

    run_faa = []
    run_bwt = []
    run_first = []
    run_after = []
    for matrix in matrices:
        final = [float(matrix[row][task_count - 1]) for row in range(task_count)]
        diag = [float(matrix[row][row]) for row in range(task_count)]
        bwt_values = [final[row] - diag[row] for row in range(old_count)]
        first_values = [float(matrix[row][row + 1]) - diag[row] for row in range(old_count)]
        after_values = [final[row] - float(matrix[row][row + 1]) for row in range(old_count)]
        run_faa.append(mean(final))
        run_bwt.append(mean(bwt_values))
        run_first.append(mean(first_values))
        run_after.append(mean(after_values))

    diag_mean = [float(mean_r[row][row]) for row in range(task_count)]
    final_mean = [float(mean_r[row][task_count - 1]) for row in range(task_count)]
    first_mean = [float(mean_r[row][row + 1]) - diag_mean[row] for row in range(old_count)]
    after_mean = [final_mean[row] - float(mean_r[row][row + 1]) for row in range(old_count)]
    bwt_mean = [final_mean[row] - diag_mean[row] for row in range(old_count)]

    old_class_total = sum(class_counts[:old_count]) if class_counts else old_count
    task_balance_factor = [
        old_class_total / (old_count * class_counts[row]) if class_counts else 1.0
        for row in range(old_count)
    ]
    headroom = [100.0 - diag_mean[row] for row in range(old_count)]
    task_masked_diagonal = optional_task_means(runs, "task_masked_diagonal", names)
    global_diagonal_gap = optional_task_means(runs, "global_diagonal_gap", names)
    first_replay_margin_crossing = optional_task_means(runs, "first_replay_margin_crossing", names)
    first_replay_margin_gain = optional_task_means(runs, "first_replay_margin_gain", names)
    calibrated_diagonal = optional_task_means(runs, "calibrated_diagonal", names)
    calibrated_diagonal_gain = optional_task_means(runs, "calibrated_diagonal_gain", names)
    calibrated_bwt_values = [
        to_float(run.get("calibrated_bwt"))
        for run in runs
        if to_float(run.get("calibrated_bwt")) is not None
    ]

    return {
        "runs": len(runs),
        "replay_loss_scope": runs[0].get("replay_loss_scope"),
        "new_loss_scope": runs[0].get("new_loss_scope", "task"),
        "calibrate_diagonal": runs[0].get("calibrate_diagonal"),
        "calibration_steps": runs[0].get("calibration_steps"),
        "budget": runs[0].get("budget"),
        "budget_mode": runs[0].get("budget_mode"),
        "task_names": names,
        "class_counts": class_counts,
        "faa": mean(run_faa),
        "faa_std": sample_std(run_faa),
        "bwt": mean(run_bwt),
        "bwt_std": sample_std(run_bwt),
        "first": mean(run_first),
        "after": mean(run_after),
        "diag": diag_mean,
        "final": final_mean,
        "first_by_task": first_mean,
        "after_by_task": after_mean,
        "bwt_by_task": bwt_mean,
        "headroom_by_task": headroom,
        "task_balance_factor": task_balance_factor,
        "task_masked_diagonal": task_masked_diagonal,
        "global_diagonal_gap": global_diagonal_gap,
        "first_replay_margin_crossing": first_replay_margin_crossing,
        "first_replay_margin_gain": first_replay_margin_gain,
        "calibrated_diagonal": calibrated_diagonal,
        "calibrated_diagonal_gain": calibrated_diagonal_gain,
        "calibrated_bwt": mean([float(v) for v in calibrated_bwt_values]) if calibrated_bwt_values else None,
        "calibrated_bwt_std": sample_std([float(v) for v in calibrated_bwt_values]) if calibrated_bwt_values else None,
        "corr_first_bwt": corr(first_mean, bwt_mean),
        "corr_diag_bwt": corr(diag_mean[:old_count], bwt_mean),
        "corr_headroom_first": corr(headroom, first_mean),
        "corr_factor_first": corr(task_balance_factor, first_mean),
        "corr_gap_first": optional_corr(global_diagonal_gap[:old_count], first_mean),
        "corr_crossing_first": optional_corr(first_replay_margin_crossing[:old_count], first_mean),
        "corr_margin_gain_first": optional_corr(first_replay_margin_gain[:old_count], first_mean),
        "corr_cal_gain_first": optional_corr(calibrated_diagonal_gain[:old_count], first_mean),
    }


def fmt(value: float) -> str:
    return f"{value:.2f}"


def label_for(folder: str) -> str:
    return METHOD_LABELS.get(folder, folder)


def render_report(sgfr: dict[str, Any], baselines: dict[str, dict[str, Any]]) -> str:
    names = sgfr["task_names"]
    old_count = len(names) - 1
    lines: list[str] = []

    lines.append("# Воспроизводимые числа для анализа BWT у SGFR")
    lines.append("")
    if sgfr.get("source") is not None:
        lines.append(f"Источник SGFR: `{sgfr['source']}`.")
        lines.append(
            f"Протокол: replay_loss_scope=`{sgfr.get('replay_loss_scope')}`, "
            f"new_loss_scope=`{sgfr.get('new_loss_scope')}`, "
            f"calibrate_diagonal=`{sgfr.get('calibrate_diagonal')}`, "
            f"calibration_steps=`{sgfr.get('calibration_steps')}`, "
            f"budget=`{sgfr.get('budget')}`, budget_mode=`{sgfr.get('budget_mode')}`."
        )
        lines.append("")
    lines.append("## Сводка")
    lines.append("")
    lines.append("| Метод | Запуски | FAA | BWT | Первый прирост | Последующее изменение |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| SGFR | {sgfr['runs']} | {fmt(sgfr['faa'])} ± {fmt(sgfr['faa_std'])} | "
        f"{fmt(sgfr['bwt'])} ± {fmt(sgfr['bwt_std'])} | {fmt(sgfr['first'])} | {fmt(sgfr['after'])} |"
    )
    for label, summary in baselines.items():
        lines.append(
            f"| {label_for(label)} | {summary['runs']} | {fmt(summary['faa'])} ± {fmt(summary['faa_std'])} | "
            f"{fmt(summary['bwt'])} ± {fmt(summary['bwt_std'])} | {fmt(summary['first'])} | {fmt(summary['after'])} |"
        )

    lines.append("")
    lines.append("## Проверки гипотезы")
    lines.append("")
    lines.append("| Величина | Значение |")
    lines.append("|---|---:|")
    lines.append(f"| corr(первый прирост, BWT) | {sgfr['corr_first_bwt']:.3f} |")
    lines.append(f"| corr(диагональ, BWT) | {sgfr['corr_diag_bwt']:.3f} |")
    lines.append(f"| corr(запас до 100, первый прирост) | {sgfr['corr_headroom_first']:.3f} |")
    lines.append(f"| corr(усиление выборки, первый прирост) | {sgfr['corr_factor_first']:.3f} |")

    lines.append("")
    lines.append("## Задачи")
    lines.append("")
    lines.append(
        "| Задача | Диагональ | Первый прирост | Последующее изменение | BWT | "
        "Запас до 100 | Усиление выборки |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    order = sorted(range(old_count), key=lambda row: sgfr["bwt_by_task"][row], reverse=True)
    for row in order:
        lines.append(
            f"| {names[row]} | {fmt(sgfr['diag'][row])} | {fmt(sgfr['first_by_task'][row])} | "
            f"{fmt(sgfr['after_by_task'][row])} | {fmt(sgfr['bwt_by_task'][row])} | "
            f"{fmt(sgfr['headroom_by_task'][row])} | {fmt(sgfr['task_balance_factor'][row])} |"
        )

    lines.append("")
    lines.append("## Разрыв условной и общей диагонали")
    lines.append("")
    if sgfr["corr_gap_first"] is None:
        lines.append(
            "В исходных JSON нет полей `task_masked_diagonal` и `global_diagonal_gap`. "
            "Новые запуски тренера SGFR сохраняют эти величины, после чего этот раздел покажет, "
            "насколько разрыв диагонали предсказывает первый повторный прирост."
        )
    else:
        lines.append(f"corr(разрыв диагонали, первый прирост) = {sgfr['corr_gap_first']:.3f}")
        lines.append("")
        lines.append("| Задача | Условная диагональ | Общая диагональ | Разрыв | Первый прирост |")
        lines.append("|---|---:|---:|---:|---:|")
        for row in order:
            masked = sgfr["task_masked_diagonal"][row]
            gap = sgfr["global_diagonal_gap"][row]
            if masked is None or gap is None:
                continue
            lines.append(
                f"| {names[row]} | {fmt(masked)} | {fmt(sgfr['diag'][row])} | "
                f"{fmt(gap)} | {fmt(sgfr['first_by_task'][row])} |"
            )

    lines.append("")
    lines.append("## Переход через границу решения")
    lines.append("")
    if sgfr["corr_crossing_first"] is None and sgfr["corr_margin_gain_first"] is None:
        lines.append(
            "В исходных JSON нет полей `first_replay_margin_crossing` и "
            "`first_replay_margin_gain`. Новые запуски тренера SGFR сохраняют эти величины, "
            "после чего этот раздел покажет, связан ли первый прирост с переходом примеров "
            "через границу решения."
        )
    else:
        if sgfr["corr_crossing_first"] is not None:
            lines.append(f"corr(доля переходов через границу, первый прирост) = {sgfr['corr_crossing_first']:.3f}")
        if sgfr["corr_margin_gain_first"] is not None:
            lines.append(f"corr(прирост среднего отступа, первый прирост) = {sgfr['corr_margin_gain_first']:.3f}")
        lines.append("")
        lines.append("| Задача | Переходы через границу | Прирост среднего отступа | Первый прирост |")
        lines.append("|---|---:|---:|---:|")
        for row in order:
            crossing = sgfr["first_replay_margin_crossing"][row]
            gain = sgfr["first_replay_margin_gain"][row]
            if crossing is None and gain is None:
                continue
            crossing_text = fmt(crossing) if crossing is not None else ""
            gain_text = fmt(gain) if gain is not None else ""
            lines.append(
                f"| {names[row]} | {crossing_text} | {gain_text} | "
                f"{fmt(sgfr['first_by_task'][row])} |"
            )

    lines.append("")
    lines.append("## Очищенная диагональ")
    lines.append("")
    if sgfr["calibrated_bwt"] is None:
        lines.append(
            "В исходных JSON нет полей `calibrated_diagonal` и `calibrated_bwt`. "
            "Новые запуски с `--calibrate-diagonal` сохраняют эти величины, чтобы "
            "отделить заниженную диагональ от настоящего обратного переноса."
        )
    else:
        lines.append(
            f"BWT после очищенной диагонали = {fmt(sgfr['calibrated_bwt'])} ± "
            f"{fmt(sgfr['calibrated_bwt_std'])}"
        )
        if sgfr["corr_cal_gain_first"] is not None:
            lines.append(
                f"corr(прирост очищенной диагонали, первый прирост) = "
                f"{sgfr['corr_cal_gain_first']:.3f}"
            )
        lines.append("")
        lines.append("| Задача | Диагональ | Очищенная диагональ | Прирост диагонали | BWT | BWT_cal |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in order:
            r_cal = sgfr["calibrated_diagonal"][row]
            cal_gain = sgfr["calibrated_diagonal_gain"][row]
            if r_cal is None:
                continue
            bwt_cal = sgfr["final"][row] - r_cal
            lines.append(
                f"| {names[row]} | {fmt(sgfr['diag'][row])} | {fmt(r_cal)} | "
                f"{fmt(cal_gain)} | {fmt(sgfr['bwt_by_task'][row])} | {fmt(bwt_cal)} |"
            )

    lines.append("")
    lines.append("## Сравнение с базовыми методами")
    lines.append("")
    lines.append("| База | Разность FAA | Разность BWT |")
    lines.append("|---|---:|---:|")
    for label, summary in baselines.items():
        lines.append(f"| {label_for(label)} | {fmt(sgfr['faa'] - summary['faa'])} | {fmt(sgfr['bwt'] - summary['bwt'])} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze first-replay BWT mechanism from Class-IL R matrices.")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--method", default="sgfr_leafnet_psize_imgnet_ae5000")
    parser.add_argument("--baseline", action="append", help="Baseline run directory name. Can be passed multiple times.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    method_source = resolve_source(args.runs_root, args.method)
    method_runs = load_run_jsons(method_source)
    if not method_runs:
        raise SystemExit(f"No method runs found in {method_source}")

    sgfr = method_summary(method_runs)
    sgfr["source"] = str(method_source)
    baselines = {}
    baseline_folders = args.baseline or ["naiveft_leafnet_e10_imgnet", "ease_leafnet_b64_imgnet", "derpp_leafnet_imgnet"]
    for folder in baseline_folders:
        source = resolve_source(args.runs_root, folder)
        runs = load_run_jsons(source)
        if runs:
            baselines[folder] = method_summary(runs)
            baselines[folder]["source"] = str(source)

    report = render_report(sgfr, baselines)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
