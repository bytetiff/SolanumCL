import argparse

from recompute_metrics import compute_metrics, find_json_files, find_matrix, load_json, normalize_matrix


def main():
    parser = argparse.ArgumentParser(description="Print per-task BWT deltas from Class-IL result JSON files.")
    parser.add_argument("path", help="JSON file or directory")
    args = parser.parse_args()

    for path in find_json_files(args.path):
        obj = load_json(path)
        raw = find_matrix(obj)
        if raw is None:
            continue
        metrics = compute_metrics(normalize_matrix(raw))
        names = obj.get("task_names") or [f"task_{i:02d}" for i in range(metrics["n_tasks"])]
        print(path)
        for idx, delta in enumerate(metrics["per_task_bwt"]):
            print(
                f"  {idx:02d} {names[idx]:<20} "
                f"diag={metrics['diagonal'][idx]:8.3f} "
                f"final={metrics['final'][idx]:8.3f} "
                f"bwt={delta:+8.3f}"
            )


if __name__ == "__main__":
    main()

