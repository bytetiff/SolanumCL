import argparse
from pathlib import Path

from check_split_overlap import read_lines


def main():
    parser = argparse.ArgumentParser(description="Check overlap between replay index/path list and test split list.")
    parser.add_argument("replay_list")
    parser.add_argument("test_list")
    args = parser.parse_args()

    replay = read_lines(Path(args.replay_list))
    test = read_lines(Path(args.test_list))
    overlap = replay & test
    print(f"replay={len(replay)} test={len(test)} replay_test_overlap={len(overlap)}")
    for item in sorted(overlap)[:20]:
        print(f"  {item}")


if __name__ == "__main__":
    main()

