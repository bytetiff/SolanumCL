import argparse
import random


def main():
    parser = argparse.ArgumentParser(description="Randomized truth test for a Python boolean expression.")
    parser.add_argument("expr")
    parser.add_argument("--vars", nargs="+", required=True)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--low", type=float, default=-1.0)
    parser.add_argument("--high", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    failures = 0
    first = None
    for _ in range(args.trials):
        env = {name: rng.uniform(args.low, args.high) for name in args.vars}
        ok = bool(eval(args.expr, {"__builtins__": {}}, env))
        if not ok:
            failures += 1
            first = first or env
    print(f"trials={args.trials} failures={failures}")
    if first:
        print(f"first_failure={first}")


if __name__ == "__main__":
    main()

