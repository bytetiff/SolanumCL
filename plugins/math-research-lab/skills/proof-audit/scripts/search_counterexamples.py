import argparse
import random


def main():
    parser = argparse.ArgumentParser(description="Randomly search for counterexamples to a Python boolean expression.")
    parser.add_argument("expr", help="Boolean Python expression, e.g. 'x*x >= x'")
    parser.add_argument("--vars", nargs="+", required=True)
    parser.add_argument("--low", type=float, default=-10.0)
    parser.add_argument("--high", type=float, default=10.0)
    parser.add_argument("--trials", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    for trial in range(args.trials):
        env = {name: rng.uniform(args.low, args.high) for name in args.vars}
        if not bool(eval(args.expr, {"__builtins__": {}}, env)):
            print(f"counterexample at trial={trial}: {env}")
            return
    print("no counterexample found")


if __name__ == "__main__":
    main()

