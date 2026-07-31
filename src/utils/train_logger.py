from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterable, TextIO


class TrainLogger:
    """Small stdout logger for experiment scripts.

    The logger formats one line at a time and does not retain history.
    """

    LEVELS = {
        "quiet": 0,
        "normal": 1,
        "verbose": 2,
        "debug": 3,
    }

    def __init__(
        self,
        level: str = "normal",
        stream: TextIO | None = None,
        flush_status: bool = True,
    ) -> None:
        if level not in self.LEVELS:
            allowed = ", ".join(self.LEVELS)
            raise ValueError(f"unknown log level: {level!r}; expected one of: {allowed}")
        self.level = level
        self._rank = self.LEVELS[level]
        self.stream = stream if stream is not None else sys.stdout
        self.flush_status = flush_status

    def enabled_for(self, level: str = "normal") -> bool:
        return self._rank >= self.LEVELS[level]

    def write(self, text: str = "", *, level: str = "normal", flush: bool = False) -> None:
        if not self.enabled_for(level):
            return
        print(text, file=self.stream, flush=flush)

    def blank(self, *, level: str = "normal") -> None:
        self.write("", level=level)

    def section(self, title: str, *, level: str = "normal") -> None:
        if not self.enabled_for(level):
            return
        self.blank(level=level)
        self.write(title, level=level, flush=self.flush_status)

    def run_start(
        self,
        run_id: int,
        total_runs: int | None,
        seed: int,
        config: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled_for("normal"):
            return
        total = f"/{total_runs}" if total_runs is not None else ""
        self.blank()
        self.write(f"Run {run_id}{total}  seed={seed}", flush=self.flush_status)
        if config:
            self.write(f"config: {self._join_items(config.items())}")

    def task_start(
        self,
        index: int,
        total: int,
        name: str,
        classes: str | Iterable[int] | None = None,
        total_classes: int | None = None,
    ) -> None:
        if not self.enabled_for("normal"):
            return
        parts = [f"Task {index:02d}/{total:02d}", name]
        if classes is not None:
            parts.append(f"classes={self._format_classes(classes)}")
        if total_classes is not None:
            parts.append(f"total={total_classes}")
        self.blank()
        self.write("  ".join(parts), flush=self.flush_status)

    def metric(
        self,
        name: str,
        value: Any,
        unit: str = "%",
        indent: int = 2,
        *,
        level: str = "normal",
    ) -> None:
        if not self.enabled_for(level):
            return
        self.write(f"{' ' * indent}{name:<11} {self._format_value(value, unit)}", level=level)

    def row(
        self,
        label: str,
        values: Iterable[Any],
        indent: int = 2,
        *,
        level: str = "normal",
    ) -> None:
        if not self.enabled_for(level):
            return
        rendered = "  ".join(str(value) for value in values if value is not None and value != "")
        self.write(f"{' ' * indent}{label:<11} {rendered}", level=level)

    def debug(self, label: str, values: Iterable[Any], indent: int = 2) -> None:
        self.row(label, values, indent=indent, level="debug")

    def run_done(
        self,
        elapsed_s: float,
        metrics: dict[str, Any],
        saved_path: str | Path | None = None,
    ) -> None:
        if not self.enabled_for("normal"):
            return
        self.blank()
        self.write(f"Run done in {self.format_duration(elapsed_s)}", flush=self.flush_status)
        self.row("metrics", self._metric_items(metrics))
        if saved_path is not None:
            self.row("saved", [saved_path])

    def summary(
        self,
        metrics: dict[str, Any],
        per_task: dict[str, Any] | None = None,
        saved_path: str | Path | None = None,
    ) -> None:
        if not self.enabled_for("normal"):
            return
        self.section("Summary")
        self.row("metrics", self._metric_items(metrics))
        if per_task and self.enabled_for("verbose"):
            self.row("per-task", [f"n={len(per_task)}"], level="verbose")
            for name, value in per_task.items():
                self.row(str(name), [value], indent=4, level="verbose")
        if saved_path is not None:
            self.row("saved", [saved_path])

    def skip(self, run_id: int, path: str | Path | None = None) -> None:
        if not self.enabled_for("normal"):
            return
        values = [f"run={run_id}"]
        if path is not None:
            values.append(path)
        self.row("skip", values)

    @staticmethod
    def format_duration(seconds: float) -> str:
        if seconds < 60.0:
            return f"{seconds:.1f}s"
        return f"{seconds / 60.0:.1f} min"

    @staticmethod
    def _format_classes(classes: str | Iterable[int]) -> str:
        if isinstance(classes, str):
            return classes
        class_ids = list(classes)
        if not class_ids:
            return "none"
        if len(class_ids) == 1:
            return str(class_ids[0])
        return f"{class_ids[0]}..{class_ids[-1]}"

    @staticmethod
    def _format_value(value: Any, unit: str) -> str:
        if isinstance(value, float):
            sign = "+" if value > 0 and unit in ("pp", "%") else ""
            return f"{sign}{value:.2f}{unit}"
        return f"{value}{unit}" if unit else str(value)

    @staticmethod
    def _metric_items(metrics: dict[str, Any]) -> list[str]:
        return [f"{key}={value}" for key, value in metrics.items()]

    @staticmethod
    def _join_items(items: Iterable[tuple[str, Any]]) -> str:
        return " | ".join(f"{key}={value}" for key, value in items)
