import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Inspect whether results expose macro task metrics or sample-weighted metrics.")
    parser.add_argument("path", help="JSON file or directory")
    args = parser.parse_args()

    paths = [Path(args.path)] if Path(args.path).is_file() else sorted(Path(args.path).rglob("*.json"))
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        keys = set(obj)
        if not ({"accuracy", "avg_acc", "R_matrix"} & keys):
            continue
        print(path)
        print(f"  avg_acc key: {'yes' if 'avg_acc' in obj else 'no'}")
        print(f"  per-task accuracy key: {'yes' if isinstance(obj.get('accuracy'), dict) else 'no'}")
        print(f"  R matrix key: {'yes' if 'R_matrix' in obj else 'no'}")
        if isinstance(obj.get("accuracy"), dict) and "avg_acc" in obj:
            values = [float(v) for v in obj["accuracy"].values()]
            macro = sum(values) / len(values)
            print(f"  macro_from_accuracy={macro:.4f} reported_avg_acc={float(obj['avg_acc']):.4f} delta={float(obj['avg_acc']) - macro:+.6f}")


if __name__ == "__main__":
    main()

