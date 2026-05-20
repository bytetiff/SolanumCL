import argparse
import csv
from pathlib import Path


FIELDS = [
    "nearby_concept",
    "object_of_study",
    "definition_overlap",
    "assumption_overlap",
    "observable_overlap",
    "falsification_difference",
    "scope_difference",
    "substitution_risk",
]


def main():
    parser = argparse.ArgumentParser(description="Create a concept-overlap table template.")
    parser.add_argument("candidate")
    parser.add_argument("--nearby", nargs="+", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    rows = []
    for concept in args.nearby:
        rows.append({
            "nearby_concept": concept,
            "object_of_study": "",
            "definition_overlap": "",
            "assumption_overlap": "",
            "observable_overlap": "",
            "falsification_difference": "",
            "scope_difference": "",
            "substitution_risk": "unknown",
        })

    if args.out:
        with open(Path(args.out), "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out}")
        return

    print(f"# Concept overlap table: {args.candidate}")
    print("| " + " | ".join(FIELDS) + " |")
    print("| " + " | ".join(["---"] * len(FIELDS)) + " |")
    for row in rows:
        print("| " + " | ".join(row[field] for field in FIELDS) + " |")


if __name__ == "__main__":
    main()

