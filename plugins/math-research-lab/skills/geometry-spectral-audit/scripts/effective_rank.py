import argparse
from pathlib import Path

import numpy as np


def load_matrix(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix == ".npz":
        data = np.load(path)
        key = "features" if "features" in data else data.files[0]
        return data[key]
    return np.loadtxt(path, delimiter="," if path.suffix == ".csv" else None)


def main():
    parser = argparse.ArgumentParser(description="Compute entropy effective rank from a feature matrix.")
    parser.add_argument("features")
    args = parser.parse_args()

    x = load_matrix(args.features)
    _, s, _ = np.linalg.svd(x, full_matrices=False)
    p = (s ** 2) / np.sum(s ** 2)
    p = p[p > 0]
    erank = float(np.exp(-np.sum(p * np.log(p))))
    stable_rank = float(np.sum(s ** 2) / (s[0] ** 2))
    print(f"entropy_effective_rank={erank:.6f}")
    print(f"stable_rank={stable_rank:.6f}")


if __name__ == "__main__":
    main()

