import argparse
import re
from pathlib import Path


LATEX_SYMBOL = re.compile(r"\\(?:[a-zA-Z]+|.)|[A-Za-z](?:_[A-Za-z0-9{}]+)?(?:\\?[A-Za-z0-9{}]*)?")


def main():
    parser = argparse.ArgumentParser(description="Extract rough candidate symbols from a text or LaTeX file.")
    parser.add_argument("path")
    args = parser.parse_args()

    text = Path(args.path).read_text(encoding="utf-8", errors="ignore")
    math_chunks = re.findall(r"\$([^$]+)\$|\\\[(.*?)\\\]|\\begin\{equation\}(.*?)\\end\{equation\}", text, flags=re.S)
    candidates = {}
    for chunk in math_chunks:
        expr = " ".join(part for part in chunk if part)
        for token in LATEX_SYMBOL.findall(expr):
            token = token.strip()
            if len(token) > 1 or token.isalpha():
                candidates[token] = candidates.get(token, 0) + 1
    for token, count in sorted(candidates.items(), key=lambda kv: (-kv[1], kv[0]))[:200]:
        print(f"{token}\t{count}")


if __name__ == "__main__":
    main()

