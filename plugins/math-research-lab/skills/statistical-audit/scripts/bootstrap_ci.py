import argparse
import json
import math
import random
from pathlib import Path


def percentile(values, p):
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def collect_values(path, key):
    values = []
    for file in Path(path).rglob("*.json"):
        obj = json.loads(file.read_text(encoding="utf-8-sig"))
        if key in obj and isinstance(obj[key], (int, float)) and not isinstance(obj[key], bool):
            values.append(float(obj[key]))
    return values


def main():
    parser = argparse.ArgumentParser(description="Bootstrap confidence interval for a JSON metric key.")
    parser.add_argument("path")
    parser.add_argument("--key", required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    values = collect_values(args.path, args.key)
    if not values:
        raise SystemExit("No values found.")

    rng = random.Random(args.seed)
    boots = []
    for _ in range(args.samples):
        sample = [rng.choice(values) for _ in values]
        boots.append(sum(sample) / len(sample))
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / max(len(values) - 1, 1))
    print(f"n={len(values)} mean={mean:.6f} std={std:.6f}")
    print(f"bootstrap_95_ci=[{percentile(boots, 0.025):.6f}, {percentile(boots, 0.975):.6f}]")


if __name__ == "__main__":
    main()
