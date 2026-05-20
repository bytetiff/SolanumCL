import argparse
from pathlib import Path

import numpy as np


def load_npz(path):
    data = np.load(Path(path))
    features = data["features"] if "features" in data else data[data.files[0]]
    labels = data["labels"] if "labels" in data else data[data.files[1]]
    return features, labels


def prototypes(features, labels):
    return {
        int(label): features[labels == label].mean(axis=0)
        for label in sorted(set(labels.tolist()))
    }


def main():
    parser = argparse.ArgumentParser(description="Compare prototypes between two feature sets.")
    parser.add_argument("left_npz")
    parser.add_argument("right_npz")
    args = parser.parse_args()

    lx, ly = load_npz(args.left_npz)
    rx, ry = load_npz(args.right_npz)
    lp = prototypes(lx, ly)
    rp = prototypes(rx, ry)
    common = sorted(set(lp) & set(rp))
    dists = [float(np.linalg.norm(lp[label] - rp[label])) for label in common]
    cos = []
    for label in common:
        denom = float(np.linalg.norm(lp[label]) * np.linalg.norm(rp[label]))
        cos.append(float(np.dot(lp[label], rp[label]) / denom) if denom else float("nan"))
    print(f"common_classes={len(common)}")
    print(f"prototype_l2_mean={np.mean(dists):.6f} median={np.median(dists):.6f}")
    print(f"prototype_cosine_mean={np.nanmean(cos):.6f} median={np.nanmedian(cos):.6f}")


if __name__ == "__main__":
    main()

