import argparse
from pathlib import Path

import numpy as np


def load_npz(path):
    data = np.load(path)
    features = data["features"] if "features" in data else data[data.files[0]]
    labels = data["labels"] if "labels" in data else data[data.files[1]]
    return features, labels


def prototypes(features, labels):
    out = {}
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        out[int(label)] = features[mask].mean(axis=0)
    return out


def main():
    parser = argparse.ArgumentParser(description="Compare full-feature and replay-buffer prototypes.")
    parser.add_argument("full_npz", help="NPZ with features and labels")
    parser.add_argument("buffer_npz", help="NPZ with features and labels")
    args = parser.parse_args()

    full_x, full_y = load_npz(Path(args.full_npz))
    buf_x, buf_y = load_npz(Path(args.buffer_npz))
    full_p = prototypes(full_x, full_y)
    buf_p = prototypes(buf_x, buf_y)

    common = sorted(set(full_p) & set(buf_p))
    if not common:
        raise SystemExit("No common labels.")
    distances = []
    cosines = []
    for label in common:
        a = full_p[label]
        b = buf_p[label]
        distances.append(float(np.linalg.norm(a - b)))
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        cosines.append(float(np.dot(a, b) / denom) if denom > 0 else float("nan"))
    print(f"common_classes={len(common)}")
    print(f"mean_l2={np.mean(distances):.6f} median_l2={np.median(distances):.6f}")
    print(f"mean_cosine={np.nanmean(cosines):.6f} median_cosine={np.nanmedian(cosines):.6f}")


if __name__ == "__main__":
    main()

