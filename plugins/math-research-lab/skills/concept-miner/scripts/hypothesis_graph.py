import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Create a lightweight hypothesis graph template.")
    parser.add_argument("claim")
    parser.add_argument("--observables", nargs="*", default=[])
    parser.add_argument("--mechanisms", nargs="*", default=[])
    parser.add_argument("--confounders", nargs="*", default=[])
    args = parser.parse_args()

    print(f"# Hypothesis graph: {args.claim}")
    print("")
    print("```text")
    print("claim")
    for obs in args.observables:
        print(f"  <- observable: {obs}")
    for mech in args.mechanisms:
        print(f"  <- candidate mechanism: {mech}")
    for conf in args.confounders:
        print(f"  <- confounder to rule out: {conf}")
    print("```")


if __name__ == "__main__":
    main()

