import argparse
import hashlib
from pathlib import Path


def digest(path, block_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Find exact duplicate files by SHA-256 hash.")
    parser.add_argument("root")
    parser.add_argument("--glob", default="*")
    args = parser.parse_args()

    buckets = {}
    for path in Path(args.root).rglob(args.glob):
        if path.is_file():
            buckets.setdefault(digest(path), []).append(path)
    groups = [paths for paths in buckets.values() if len(paths) > 1]
    print(f"duplicate_hash_groups={len(groups)}")
    for paths in groups[:20]:
        print("group")
        for path in paths[:10]:
            print(f"  {path}")


if __name__ == "__main__":
    main()

