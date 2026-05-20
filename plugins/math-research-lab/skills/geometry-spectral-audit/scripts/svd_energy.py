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
    parser = argparse.ArgumentParser(description="Compute SVD energy captured by top-k directions.")
    parser.add_argument("features")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    x = load_matrix(args.features)
    _, s, _ = np.linalg.svd(x, full_matrices=False)
    energy = s ** 2
    print(f"samples={x.shape[0]} dim={x.shape[1]} rank={len(s)}")
    print(f"top_{args.k}_energy={float(np.sum(energy[:args.k]) / np.sum(energy)):.6f}")
    print("singular_values=" + ", ".join(f"{v:.6g}" for v in s[: min(10, len(s))]))


if __name__ == "__main__":
    main()

