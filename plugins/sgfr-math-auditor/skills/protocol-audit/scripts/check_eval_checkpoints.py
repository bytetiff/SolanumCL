import argparse

from pathlib import Path

from sys import path as sys_path

sys_path.append(str(Path(__file__).resolve().parents[2] / "bwt-audit" / "scripts"))
from recompute_metrics import compute_metrics, find_json_files, find_matrix, load_json, normalize_matrix


def main():
    parser = argparse.ArgumentParser(description="Check whether evaluation matrices contain the expected Class-IL checkpoints.")
    parser.add_argument("path", help="JSON file or directory")
    args = parser.parse_args()

    for path in find_json_files(args.path):
        obj = load_json(path)
        raw = find_matrix(obj)
        if raw is None:
            continue
        matrix = normalize_matrix(raw)
        metrics = compute_metrics(matrix)
        n = metrics["n_tasks"]
        print(path)
        print(f"  checkpoints={n} tasks={n} orientation={metrics['orientation']}")
        print(f"  diagonal available: {'yes' if all(v is not None for v in metrics['diagonal']) else 'no'}")
        print(f"  final row/column available: {'yes' if all(v is not None for v in metrics['final']) else 'no'}")
        print(f"  old tasks used for BWT={n - 1}; final task excluded=yes")


if __name__ == "__main__":
    main()

