import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Compute top-1 minus top-2 margins from logits.")
    parser.add_argument("logits", help=".npy file with shape [n_samples, n_classes]")
    parser.add_argument("--labels", help="optional .npy labels for correct-class margin")
    args = parser.parse_args()

    logits = np.load(Path(args.logits))
    if logits.ndim != 2:
        raise SystemExit("Expected 2D logits.")
    sorted_logits = np.sort(logits, axis=1)
    top12 = sorted_logits[:, -1] - sorted_logits[:, -2]
    print(f"samples={logits.shape[0]} classes={logits.shape[1]}")
    print(f"top1_top2_margin_mean={np.mean(top12):.6f} median={np.median(top12):.6f}")
    if args.labels:
        labels = np.load(Path(args.labels))
        true_logits = logits[np.arange(len(labels)), labels]
        masked = logits.copy()
        masked[np.arange(len(labels)), labels] = -np.inf
        true_margin = true_logits - np.max(masked, axis=1)
        print(f"true_class_margin_mean={np.mean(true_margin):.6f} median={np.median(true_margin):.6f}")


if __name__ == "__main__":
    main()

