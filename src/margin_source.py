"""Utilities for attributing global-margin failures to task sources."""

from __future__ import annotations

from typing import Any, Sequence


SOURCE_KEYS = ("same_task", "previous_task", "later_seen_task", "unknown_task")


def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 3) if total > 0 else 0.0


def summarize_margin_sources(
    margins: Sequence[float],
    rival_ids: Sequence[int],
    eval_task_idx: int,
    all_task_class_ids: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Summarize which task owns the strongest rival class for margin failures."""
    total = min(len(margins), len(rival_ids))
    class_to_task = {
        int(class_id): task_idx
        for task_idx, class_ids in enumerate(all_task_class_ids)
        for class_id in class_ids
    }

    all_counts = {key: 0 for key in SOURCE_KEYS}
    negative_counts = {key: 0 for key in SOURCE_KEYS}
    negative_total = 0

    for margin, rival_id in zip(margins[:total], rival_ids[:total]):
        rival_task = class_to_task.get(int(rival_id))
        if rival_task is None:
            source = "unknown_task"
        elif rival_task == eval_task_idx:
            source = "same_task"
        elif rival_task < eval_task_idx:
            source = "previous_task"
        else:
            source = "later_seen_task"

        all_counts[source] += 1
        if float(margin) <= 0.0:
            negative_counts[source] += 1
            negative_total += 1

    summary: dict[str, Any] = {
        "total": total,
        "negative": negative_total,
        "negative_rate": _pct(negative_total, total),
    }
    for key in SOURCE_KEYS:
        summary[f"all_{key}"] = all_counts[key]
        summary[f"all_{key}_pct"] = _pct(all_counts[key], total)
        summary[f"negative_{key}"] = negative_counts[key]
        summary[f"negative_{key}_pct"] = _pct(negative_counts[key], negative_total)
    return summary
