import argparse
import re
from pathlib import Path


LEVEL_PATTERNS = {
    "metric": ["accuracy", "bwt", "forgetting", "loss", "auc", "rmse", "metric"],
    "mechanism": ["because", "mechanism", "drives", "causes", "gradient", "margin", "replay"],
    "assumption": ["assume", "suppose", "under", "if", "provided"],
    "empirical observation": ["observed", "achieves", "improves", "outperforms", "experiment"],
    "theoretical explanation": ["lemma", "theorem", "proposition", "guarantee", "bound"],
    "implementation detail": ["buffer", "batch", "learning rate", "checkpoint", "script", "code"],
}


def main():
    parser = argparse.ArgumentParser(description="Classify sentences by claim level.")
    parser.add_argument("path")
    args = parser.parse_args()

    text = Path(args.path).read_text(encoding="utf-8", errors="ignore").replace("\n", " ")
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    for sent in sentences:
        low = sent.lower()
        levels = [
            level
            for level, patterns in LEVEL_PATTERNS.items()
            if any(pattern in low for pattern in patterns)
        ]
        if levels:
            print(f"[{', '.join(levels)}] {sent}")


if __name__ == "__main__":
    main()

