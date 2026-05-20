import argparse
import csv
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Report z-score anomalies in a CSV numeric column.")
    parser.add_argument("csv_path")
    parser.add_argument("--column", required=True)
    parser.add_argument("--threshold", type=float, default=2.0)
    args = parser.parse_args()

    rows = []
    with open(Path(args.csv_path), "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get(args.column) not in (None, ""):
                rows.append(row)
    values = [float(row[args.column]) for row in rows]
    mean = statistics.mean(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    for row, value in zip(rows, values):
        z = 0.0 if stdev == 0 else (value - mean) / stdev
        if abs(z) >= args.threshold:
            print(f"z={z:+.3f} value={value:.6f} row={row}")


if __name__ == "__main__":
    main()

