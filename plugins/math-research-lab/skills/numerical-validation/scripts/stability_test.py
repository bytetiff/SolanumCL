import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Compute mean/std for a metric over JSON files.")
    parser.add_argument("path")
    parser.add_argument("--key", required=True)
    args = parser.parse_args()

    values = []
    for path in Path(args.path).rglob("*.json"):
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
        if args.key in obj:
            values.append(float(obj[args.key]))
    if not values:
        raise SystemExit("No values found.")
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1))
    print(f"n={len(values)} {args.key}_mean={mean:.6f} {args.key}_std={std:.6f}")


if __name__ == "__main__":
    main()

