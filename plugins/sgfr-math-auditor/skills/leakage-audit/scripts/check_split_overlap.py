import argparse
from pathlib import Path


def read_lines(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return {line.strip() for line in f if line.strip()}


def main():
    parser = argparse.ArgumentParser(description="Check exact overlap between two split files.")
    parser.add_argument("left")
    parser.add_argument("right")
    args = parser.parse_args()

    left = read_lines(Path(args.left))
    right = read_lines(Path(args.right))
    overlap = left & right
    print(f"left={len(left)} right={len(right)} overlap={len(overlap)}")
    for item in sorted(overlap)[:20]:
        print(f"  {item}")
    if len(overlap) > 20:
        print(f"  ... {len(overlap) - 20} more")


if __name__ == "__main__":
    main()

