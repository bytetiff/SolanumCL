import argparse
import json
import random
from pathlib import Path


def collect(path, key):
    out = []
    for file in Path(path).rglob("*.json"):
        obj = json.loads(file.read_text(encoding="utf-8-sig"))
        if key in obj and isinstance(obj[key], (int, float)) and not isinstance(obj[key], bool):
            out.append(float(obj[key]))
    return out


def main():
    parser = argparse.ArgumentParser(description="Two-sample permutation test for JSON metric keys.")
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--key", required=True)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    left = collect(args.left, args.key)
    right = collect(args.right, args.key)
    if not left or not right:
        raise SystemExit("Missing values.")
    observed = sum(left) / len(left) - sum(right) / len(right)
    pooled = left + right
    rng = random.Random(args.seed)
    count = 0
    for _ in range(args.trials):
        rng.shuffle(pooled)
        a = pooled[: len(left)]
        b = pooled[len(left) :]
        diff = sum(a) / len(a) - sum(b) / len(b)
        if abs(diff) >= abs(observed):
            count += 1
    print(f"left_n={len(left)} right_n={len(right)} observed_diff={observed:.6f}")
    print(f"two_sided_p={(count + 1) / (args.trials + 1):.6f}")


if __name__ == "__main__":
    main()
