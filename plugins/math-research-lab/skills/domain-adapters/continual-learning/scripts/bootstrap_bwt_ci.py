import argparse
import random

from recompute_metrics import compute_metrics, find_json_files, find_matrix, load_json, normalize_matrix


def percentile(values, p):
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def main():
    parser = argparse.ArgumentParser(description="Bootstrap confidence intervals for BWT over run JSON files.")
    parser.add_argument("path", help="Directory containing run result JSON files")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    values = []
    for path in find_json_files(args.path):
        obj = load_json(path)
        raw = find_matrix(obj)
        if raw is None:
            continue
        values.append(compute_metrics(normalize_matrix(raw))["bwt"])

    if not values:
        raise SystemExit("No BWT values found.")

    rng = random.Random(args.seed)
    boots = []
    for _ in range(args.samples):
        sample = [rng.choice(values) for _ in values]
        boots.append(sum(sample) / len(sample))

    mean = sum(values) / len(values)
    print(f"runs={len(values)} mean_bwt={mean:.4f}")
    print(f"bootstrap_95_ci=[{percentile(boots, 0.025):.4f}, {percentile(boots, 0.975):.4f}]")


if __name__ == "__main__":
    main()

