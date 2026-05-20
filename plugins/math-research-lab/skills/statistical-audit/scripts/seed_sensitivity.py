import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Report metric sensitivity over seeds from JSON result files.")
    parser.add_argument("path")
    parser.add_argument("--keys", nargs="+", default=["avg_acc", "bwt", "avg_forgetting"])
    args = parser.parse_args()

    rows = []
    for file in Path(args.path).rglob("*.json"):
        obj = json.loads(file.read_text(encoding="utf-8-sig"))
        if any(key in obj for key in args.keys):
            rows.append((file, obj))
    if not rows:
        raise SystemExit("No result JSON files found.")

    for key in args.keys:
        values = [
            float(obj[key])
            for _, obj in rows
            if key in obj and isinstance(obj[key], (int, float)) and not isinstance(obj[key], bool)
        ]
        if not values:
            continue
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1))
        print(f"{key}: n={len(values)} mean={mean:.6f} std={std:.6f} min={min(values):.6f} max={max(values):.6f}")


if __name__ == "__main__":
    main()
