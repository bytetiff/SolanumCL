import argparse

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Finite-difference check for a scalar Python expression and gradient expression.")
    parser.add_argument("function", help="Python expression in x, e.g. 'np.sum(x**2)'")
    parser.add_argument("gradient", help="Python expression in x, e.g. '2*x'")
    parser.add_argument("--dim", type=int, default=5)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x = rng.normal(size=args.dim)
    env = {"np": np, "x": x}
    analytic = np.asarray(eval(args.gradient, {"__builtins__": {}}, env), dtype=float)
    numeric = np.zeros_like(x)
    for i in range(args.dim):
        step = np.zeros_like(x)
        step[i] = args.eps
        env["x"] = x + step
        fp = float(eval(args.function, {"__builtins__": {}}, env))
        env["x"] = x - step
        fm = float(eval(args.function, {"__builtins__": {}}, env))
        numeric[i] = (fp - fm) / (2 * args.eps)
    print(f"max_abs_error={np.max(np.abs(analytic - numeric)):.6e}")
    print(f"analytic={analytic}")
    print(f"numeric={numeric}")


if __name__ == "__main__":
    main()

