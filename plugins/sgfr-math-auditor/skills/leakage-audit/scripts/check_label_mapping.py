import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Check label mapping JSON files for duplicate ids or labels.")
    parser.add_argument("path")
    args = parser.parse_args()

    with open(args.path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict):
        labels = list(obj.keys())
        ids = list(obj.values())
    else:
        raise SystemExit("Expected a JSON object mapping labels to ids.")

    duplicate_labels = sorted({x for x in labels if labels.count(x) > 1})
    duplicate_ids = sorted({x for x in ids if ids.count(x) > 1})
    print(f"labels={len(labels)} ids={len(ids)}")
    print(f"duplicate_labels={duplicate_labels or 'none'}")
    print(f"duplicate_ids={duplicate_ids or 'none'}")


if __name__ == "__main__":
    main()

