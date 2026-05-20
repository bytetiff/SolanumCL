import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Compute top-1/top-2 and optional true-class margins from logits.")
    parser.add_argument("logits")
    parser.add_argument("--labels")
    args = parser.parse_args()

    logits = np.load(Path(args.logits))
    sorted_logits = np.sort(logits, axis=1)
    margin = sorted_logits[:, -1] - sorted_logits[:, -2]
    print(f"top1_top2_margin_mean={np.mean(margin):.6f} median={np.median(margin):.6f}")
    if args.labels:
        labels = np.load(Path(args.labels)).astype(int)
        true_logits = logits[np.arange(len(labels)), labels]
        masked = logits.copy()
        masked[np.arange(len(labels)), labels] = -np.inf
        true_margin = true_logits - np.max(masked, axis=1)
        print(f"true_margin_mean={np.mean(true_margin):.6f} median={np.median(true_margin):.6f}")


if __name__ == "__main__":
    main()

