from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SOURCE = (
    ROOT
    / "reports"
    / "runs"
    / "sgfr_cifar100_rcal_old"
    / "sgfr_cifar100_rcal200_results.json"
)
DEFAULT_OUTPUT = ROOT / "reports" / "sgfr-bwt-analysis" / "margin_source_audit.md"
SOURCE_KEYS = ("same_task", "previous_task", "later_seen_task", "unknown_task")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_runs(source: Path) -> list[dict[str, Any]]:
    if source.is_file():
        obj = load_json(source)
        if isinstance(obj, dict) and isinstance(obj.get("all_results"), list):
            runs = [run for run in obj["all_results"] if isinstance(run, dict)]
        elif isinstance(obj, dict):
            runs = [obj]
        else:
            raise ValueError(f"cannot load runs from {source}")
    else:
        runs = [
            obj
            for obj in (load_json(path) for path in sorted(source.glob("run_*_result.json")))
            if isinstance(obj, dict)
        ]
    runs = [run for run in runs if run.get("R_matrix") is not None]
    if not runs:
        raise ValueError(f"no run results found in {source}")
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


def task_source(run: dict[str, Any], key: str, task_name: str) -> dict[str, Any] | None:
    raw = run.get(key)
    if isinstance(raw, dict) and isinstance(raw.get(task_name), dict):
        return raw[task_name]
    return None


def source_mean(runs: list[dict[str, Any]], key: str, task_name: str, field: str) -> float | None:
    values = []
    for run in runs:
        summary = task_source(run, key, task_name)
        if summary is None:
            continue
        value = to_float(summary.get(field))
        if value is not None:
            values.append(value)
    return mean(values) if values else None


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}"


def pct_fields(prefix: str) -> list[str]:
    return [f"{prefix}_{key}_pct" for key in SOURCE_KEYS]


def aggregate_source_block(
    runs: list[dict[str, Any]],
    key: str,
    task_names: list[str],
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for field in ["negative_rate", *pct_fields("negative")]:
        values = []
        for task in task_names:
            value = source_mean(runs, key, task, field)
            if value is not None:
                values.append(value)
        result[field] = mean(values) if values else None
    return result


def infer_task_names(runs: list[dict[str, Any]]) -> list[str]:
    task_names = list(runs[0].get("task_names") or [])
    if task_names:
        return task_names
    raw = runs[0].get("diagonal_margin_source")
    return sorted(raw.keys()) if isinstance(raw, dict) else []


def render_source_row(label: str, block: dict[str, float | None]) -> str:
    return (
        "| {label} | {neg} | {same} | {prev} | {later} | {unknown} |"
    ).format(
        label=label,
        neg=fmt(block.get("negative_rate")),
        same=fmt(block.get("negative_same_task_pct")),
        prev=fmt(block.get("negative_previous_task_pct")),
        later=fmt(block.get("negative_later_seen_task_pct")),
        unknown=fmt(block.get("negative_unknown_task_pct")),
    )


def render_report(runs: list[dict[str, Any]], source: Path) -> str:
    task_names = infer_task_names(runs)
    old_task_names = task_names[:-1]
    has_fields = any(isinstance(run.get("diagonal_margin_source"), dict) for run in runs)
    has_first = any(isinstance(run.get("first_replay_margin_source"), dict) for run in runs)

    lines = [
        "# Margin Source Audit",
        "",
        f"Источник: `{source}`.",
        f"Запуски: {len(runs)}.",
        "",
    ]
    if not has_fields:
        lines.extend(
            [
                "В этих JSON нет поля `diagonal_margin_source`.",
                "",
                "Нужно заново запустить SGFR после обновления тренера. Новые результаты будут сохранять источник сильнейшего конкурента для каждого отрицательного глобального отступа.",
                "",
            ]
        )
        return "\n".join(lines)

    diag_old = aggregate_source_block(runs, "diagonal_margin_source", old_task_names)
    diag_all = aggregate_source_block(runs, "diagonal_margin_source", task_names)
    first = (
        aggregate_source_block(runs, "first_replay_margin_source", old_task_names)
        if has_first
        else {}
    )

    lines.extend(
        [
            "## Средний источник отрицательных отступов",
            "",
            "| Срез | Ошибочные отступы | Та же задача | Старые задачи | Поздние виденные задачи | Неизвестно |",
            "|---|---:|---:|---:|---:|---:|",
            render_source_row("Диагональ старых задач, BWT-срез", diag_old),
            render_source_row("Диагональ всех задач, справочно", diag_all),
        ]
    )
    if first:
        lines.append(render_source_row("Первый replay старых задач", first))

    lines.extend(
        [
            "",
            "## По задачам",
            "",
            "| Задача | Диагональ: ошибки | Диагональ: та же | Диагональ: старые | Первый replay: ошибки | Первый replay: поздние |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for task in old_task_names:
        lines.append(
            "| {task} | {d_neg} | {d_same} | {d_prev} | {f_neg} | {f_later} |".format(
                task=task,
                d_neg=fmt(source_mean(runs, "diagonal_margin_source", task, "negative_rate")),
                d_same=fmt(
                    source_mean(
                        runs,
                        "diagonal_margin_source",
                        task,
                        "negative_same_task_pct",
                    )
                ),
                d_prev=fmt(
                    source_mean(
                        runs,
                        "diagonal_margin_source",
                        task,
                        "negative_previous_task_pct",
                    )
                ),
                f_neg=fmt(source_mean(runs, "first_replay_margin_source", task, "negative_rate")),
                f_later=fmt(
                    source_mean(
                        runs,
                        "first_replay_margin_source",
                        task,
                        "negative_later_seen_task_pct",
                    )
                ),
            )
        )

    lines.extend(
        [
            "",
            "## Как читать",
            "",
            "Если на диагонали доминируют `Старые задачи`, то низкая строгая диагональ в основном вызвана межзадачной конкуренцией со старыми классами.",
            "",
            "Если доминирует `Та же задача`, то проблема ближе к обычной внутритасковой ошибке классификации, а не к глобальному расположению головы.",
            "",
            "Если после первого replay резко падает доля ошибочных отступов, это прямой диагностический след коррекции глобальных границ решения.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit task source of global-margin failures.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = load_runs(args.source)
    text = render_report(runs, args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
