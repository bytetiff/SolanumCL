import argparse
from pathlib import Path

import sympy as sp


def main():
    parser = argparse.ArgumentParser(description="Check consecutive algebraic expressions for equality.")
    parser.add_argument("path", help="Text file with one expression per line")
    parser.add_argument("--symbols", nargs="*", default=[])
    args = parser.parse_args()

    namespace = {name: sp.symbols(name) for name in args.symbols}
    expressions = []
    for line in Path(args.path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            expressions.append(sp.sympify(line, locals=namespace))

    for i in range(len(expressions) - 1):
        diff = sp.simplify(expressions[i] - expressions[i + 1])
        print(f"step {i}->{i+1}: {'OK' if diff == 0 else 'CHECK'} diff={diff}")


if __name__ == "__main__":
    main()

