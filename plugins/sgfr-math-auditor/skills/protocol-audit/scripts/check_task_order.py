import argparse
import json
from pathlib import Path


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Check task names and class-to-task mappings in result/config JSON files.")
    parser.add_argument("path", help="JSON file or directory")
    args = parser.parse_args()

    paths = [Path(args.path)] if Path(args.path).is_file() else sorted(Path(args.path).rglob("*.json"))
    checked = 0
    for path in paths:
        obj = load_json(path)
        if "task_names" not in obj and "task_class_ids" not in obj:
            continue
        checked += 1
        names = obj.get("task_names") or []
        class_ids = obj.get("task_class_ids") or []
        flattened = [cid for group in class_ids for cid in group]
        duplicates = sorted({cid for cid in flattened if flattened.count(cid) > 1})
        print(path)
        print(f"  tasks={len(names) or len(class_ids)}")
        if names:
            print(f"  first={names[0]} last={names[-1]}")
        if class_ids:
            print(f"  classes={len(flattened)} disjoint={'yes' if not duplicates else 'no'}")
            if duplicates:
                print(f"  duplicate class ids={duplicates[:20]}")
            sizes = [len(group) for group in class_ids]
            print(f"  task size range={min(sizes)}..{max(sizes)}")

    if checked == 0:
        raise SystemExit("No task mappings found.")


if __name__ == "__main__":
    main()

