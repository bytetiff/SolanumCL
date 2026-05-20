import argparse

import sympy as sp


def main():
    parser = argparse.ArgumentParser(description="Verify a symbolic identity with SymPy.")
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--symbols", nargs="*", default=[])
    args = parser.parse_args()

    namespace = {name: sp.symbols(name) for name in args.symbols}
    left = sp.sympify(args.left, locals=namespace)
    right = sp.sympify(args.right, locals=namespace)
    diff = sp.simplify(left - right)
    print(f"simplified_difference={diff}")
    print(f"identity_holds={'yes' if diff == 0 else 'unknown_or_no'}")


if __name__ == "__main__":
    main()

