import argparse
import re
from pathlib import Path


PATTERNS = [
    "assume",
    "assuming",
    "suppose",
    "let",
    "under",
    "provided",
    "if",
    "when",
    "where",
]


def main():
    parser = argparse.ArgumentParser(description="Extract assumption-like sentences from a research text.")
    parser.add_argument("path")
    args = parser.parse_args()

    text = Path(args.path).read_text(encoding="utf-8", errors="ignore").replace("\n", " ")
    sentences = re.split(r"(?<=[.!?])\s+", text)
    rows = []
    for sent in sentences:
        low = sent.lower()
        if any(p in low for p in PATTERNS):
            rows.append(sent.strip())
    print("| # | Candidate assumption |")
    print("|---|---|")
    for i, sent in enumerate(rows, 1):
        safe = sent.replace("|", "\\|")
        print(f"| {i} | {safe} |")


if __name__ == "__main__":
    main()

