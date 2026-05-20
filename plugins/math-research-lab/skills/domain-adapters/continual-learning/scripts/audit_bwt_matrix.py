import argparse
from pathlib import Path

from recompute_metrics import compute_metrics, find_json_files, find_matrix, load_json, normalize_matrix


def matrix_shape_report(matrix, orientation):
    n = len(matrix)
    missing_diag = []
    missing_final = []
    unexpected_future = []

    for task in range(n):
        diag = matrix[task][task] if orientation == "task_by_checkpoint" else matrix[task][task]
        if diag is None:
            missing_diag.append(task)

    if orientation == "task_by_checkpoint":
        final = [matrix[task][n - 1] for task in range(n)]
        for task in range(n):
            for checkpoint in range(task):
                if matrix[task][checkpoint] is not None:
                    unexpected_future.append((task, checkpoint))
    else:
        final = [matrix[n - 1][task] for task in range(n)]
        for checkpoint in range(n):
            for task in range(checkpoint + 1, n):
                if matrix[checkpoint][task] is not None:
                    unexpected_future.append((checkpoint, task))

    missing_final = [i for i, value in enumerate(final) if value is None]
    return missing_diag, missing_final, unexpected_future


def main():
    parser = argparse.ArgumentParser(description="Audit Class-IL BWT matrices for common metric mistakes.")
    parser.add_argument("path", help="JSON file or directory")
    args = parser.parse_args()

    found = 0
    for path in find_json_files(args.path):
        obj = load_json(path)
        raw = find_matrix(obj)
        if raw is None:
            continue
        found += 1
        matrix = normalize_matrix(raw)
        metrics = compute_metrics(matrix)
        missing_diag, missing_final, unexpected_future = matrix_shape_report(matrix, metrics["orientation"])

        print(f"{Path(path)}")
        print(f"  orientation: {metrics['orientation']}")
        print(f"  tasks: {metrics['n_tasks']}")
        print(f"  recomputed: FAA={metrics['faa']:.4f}, BWT={metrics['bwt']:.4f}, FM={metrics['fm']:.4f}")
        print(f"  BWT excludes final task: yes ({metrics['n_tasks'] - 1} old tasks)")
        print(f"  missing diagonal entries: {missing_diag or 'none'}")
        print(f"  missing final entries: {missing_final or 'none'}")
        print(f"  future-task entries present before learning: {unexpected_future[:8] or 'none'}")
        if len(unexpected_future) > 8:
            print(f"  future-task entries truncated: {len(unexpected_future)} total")

    if found == 0:
        raise SystemExit("No accuracy matrices found.")


if __name__ == "__main__":
    main()

