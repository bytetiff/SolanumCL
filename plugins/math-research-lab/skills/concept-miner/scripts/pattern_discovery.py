import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Find simple high/low repeated patterns in a numeric CSV table.")
    parser.add_argument("csv_path")
    parser.add_argument("--group", default="")
    args = parser.parse_args()

    with open(Path(args.csv_path), "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("Empty CSV.")

    numeric = []
    for key in rows[0]:
        try:
            [float(row[key]) for row in rows if row.get(key) not in (None, "")]
            numeric.append(key)
        except ValueError:
            pass

    groups = defaultdict(list)
    if args.group and args.group in rows[0]:
        for row in rows:
            groups[row[args.group]].append(row)
    else:
        groups["all"] = rows

    for group, items in groups.items():
        print(f"[{group}] n={len(items)}")
        for key in numeric:
            vals = [float(row[key]) for row in items if row.get(key) not in (None, "")]
            if vals:
                print(f"  {key}: mean={sum(vals)/len(vals):.6f} min={min(vals):.6f} max={max(vals):.6f}")


if __name__ == "__main__":
    main()

