import argparse
import csv
import math
from pathlib import Path


def pearson(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def main():
    parser = argparse.ArgumentParser(description="Correlate a geometry column with a per-task BWT column in a CSV file.")
    parser.add_argument("csv_path")
    parser.add_argument("--x", required=True, help="geometry column name")
    parser.add_argument("--y", default="bwt", help="BWT column name")
    args = parser.parse_args()

    xs = []
    ys = []
    with open(Path(args.csv_path), "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get(args.x) not in (None, "") and row.get(args.y) not in (None, ""):
                xs.append(float(row[args.x]))
                ys.append(float(row[args.y]))
    if len(xs) < 2:
        raise SystemExit("Need at least two rows.")
    print(f"n={len(xs)} pearson({args.x},{args.y})={pearson(xs, ys):.6f}")


if __name__ == "__main__":
    main()

