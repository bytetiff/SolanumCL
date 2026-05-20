import argparse
import json
import math
from pathlib import Path


MATRIX_KEYS = ("R_matrix", "R", "accuracy_matrix", "acc_matrix", "task_accuracy_matrix")


def load_json(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def find_json_files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(p.rglob("*.json"))


def find_matrix(obj):
    if isinstance(obj, dict):
        for key in MATRIX_KEYS:
            if key in obj:
                return obj[key]
        for value in obj.values():
            found = find_matrix(value)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_matrix(value)
            if found is not None:
                return found
    return None


def to_float(x):
    if x is None:
        return None
    try:
        y = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(y):
        return None
    return y


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_aggregate_result(obj):
    return isinstance(obj, dict) and "run_id" not in obj and is_number(obj.get("runs"))


def normalize_matrix(raw):
    matrix = [[to_float(v) for v in row] for row in raw]
    if not matrix or any(len(row) != len(matrix) for row in matrix):
        raise ValueError("expected a square task accuracy matrix")
    return matrix


def infer_orientation(matrix):
    n = len(matrix)
    below_null = sum(matrix[i][j] is None for i in range(n) for j in range(i))
    above_null = sum(matrix[i][j] is None for i in range(n) for j in range(i + 1, n))
    if below_null > above_null:
        return "task_by_checkpoint"
    if above_null > below_null:
        return "checkpoint_by_task"
    return "unknown"


def get_acc(matrix, checkpoint, task, orientation):
    if orientation == "task_by_checkpoint":
        return matrix[task][checkpoint]
    return matrix[checkpoint][task]


def compute_metrics(matrix, orientation=None):
    n = len(matrix)
    orientation = orientation or infer_orientation(matrix)
    if orientation == "unknown":
        orientation = "checkpoint_by_task"

    final = [get_acc(matrix, n - 1, task, orientation) for task in range(n)]
    diag = [get_acc(matrix, task, task, orientation) for task in range(n)]

    if any(v is None for v in final) or any(v is None for v in diag):
        raise ValueError("matrix is missing final or diagonal entries")

    faa = sum(final) / n
    per_task_bwt = [final[i] - diag[i] for i in range(n - 1)]
    bwt = sum(per_task_bwt) / (n - 1)

    per_task_fm = []
    per_task_fm_with_diag = []
    for task in range(n - 1):
        values = [
            get_acc(matrix, checkpoint, task, orientation)
            for checkpoint in range(task + 1, n - 1)
        ]
        values = [v for v in values if v is not None]
        per_task_fm.append(max(max(values) - final[task], 0.0) if values else 0.0)
        values_with_diag = [
            get_acc(matrix, checkpoint, task, orientation)
            for checkpoint in range(task, n - 1)
        ]
        values_with_diag = [v for v in values_with_diag if v is not None]
        per_task_fm_with_diag.append(
            max(max(values_with_diag) - final[task], 0.0) if values_with_diag else 0.0
        )
    fm = sum(per_task_fm) / (n - 1)
    fm_with_diag = sum(per_task_fm_with_diag) / (n - 1)

    return {
        "n_tasks": n,
        "orientation": orientation,
        "faa": faa,
        "bwt": bwt,
        "fm": fm,
        "fm_with_diag": fm_with_diag,
        "final": final,
        "diagonal": diag,
        "per_task_bwt": per_task_bwt,
        "per_task_fm": per_task_fm,
        "per_task_fm_with_diag": per_task_fm_with_diag,
    }


def main():
    parser = argparse.ArgumentParser(description="Recompute FAA, BWT, and FM from Class-IL accuracy matrices.")
    parser.add_argument("path", help="JSON file or directory containing run result JSON files")
    parser.add_argument("--orientation", choices=["task_by_checkpoint", "checkpoint_by_task"], default=None)
    parser.add_argument("--include-aggregate", action="store_true", help="also process aggregate summary JSON files")
    args = parser.parse_args()

    rows = []
    for path in find_json_files(args.path):
        try:
            obj = load_json(path)
            if is_aggregate_result(obj) and not args.include_aggregate:
                continue
            raw = find_matrix(obj)
            if raw is None:
                continue
            metrics = compute_metrics(normalize_matrix(raw), args.orientation)
            rows.append((path, obj, metrics))
        except Exception as exc:
            print(f"[WARN] {path}: {exc}")

    if not rows:
        raise SystemExit("No usable accuracy matrices found.")

    for path, obj, metrics in rows:
        print(f"{path}")
        print(f"  orientation={metrics['orientation']} tasks={metrics['n_tasks']}")
        print(
            f"  FAA={metrics['faa']:.4f}  BWT={metrics['bwt']:.4f}  "
            f"FM={metrics['fm']:.4f}  FM_with_diag={metrics['fm_with_diag']:.4f}"
        )
        for key, metric_key in (("avg_acc", "faa"), ("bwt", "bwt"), ("avg_forgetting", "fm")):
            if key in obj and is_number(obj[key]):
                delta = float(obj[key]) - metrics[metric_key]
                print(f"  reported {key}={float(obj[key]):.4f}  delta={delta:+.6f}")

    if len(rows) > 1:
        for label in ("faa", "bwt", "fm"):
            values = [m[label] for _, _, m in rows]
            mean = sum(values) / len(values)
            if len(values) > 1:
                var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
                std = math.sqrt(var)
            else:
                std = 0.0
            print(f"summary {label.upper()}={mean:.4f} +/- {std:.4f} over {len(values)} runs")


if __name__ == "__main__":
    main()
