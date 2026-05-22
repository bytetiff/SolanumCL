import argparse
import json
from pathlib import Path


WEIGHTS = {
    "discrimination_power": 3.0,
    "falsification_power": 3.0,
    "mechanism_visibility": 2.0,
    "replication_value": 1.0,
    "cost": -1.5,
    "implementation_risk": -1.0,
    "runtime": -0.5,
}


def load_experiments(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(obj, list):
        return obj
    return obj.get("experiments", [])


def score(experiment):
    total = 0.0
    for key, weight in WEIGHTS.items():
        value = experiment.get(key, 0)
        if isinstance(value, bool):
            value = 1 if value else 0
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        total += weight * value
    return total


def main():
    parser = argparse.ArgumentParser(description="Rank next experiments by expected information gain.")
    parser.add_argument("path", help="JSON file with an experiments array.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = []
    for experiment in load_experiments(args.path):
        rows.append({
            "name": experiment.get("name", "unnamed"),
            "score": score(experiment),
            "distinguishes": experiment.get("distinguishes", ""),
            "falsifies_if": experiment.get("falsifies_if", ""),
            "minimum_output": experiment.get("minimum_output", ""),
        })
    rows.sort(key=lambda row: row["score"], reverse=True)

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    print("# Ranked Next Experiments")
    print("")
    print("| Rank | Experiment | Score | Distinguishes | Falsifies If | Minimum Output |")
    print("|---:|---|---:|---|---|---|")
    for rank, row in enumerate(rows, start=1):
        name = str(row["name"]).replace("|", "\\|")
        distinguishes = str(row["distinguishes"]).replace("|", "\\|")
        falsifies_if = str(row["falsifies_if"]).replace("|", "\\|")
        minimum_output = str(row["minimum_output"]).replace("|", "\\|")
        print(
            f"| {rank} | {name} | {row['score']:.2f} | {distinguishes} | "
            f"{falsifies_if} | {minimum_output} |"
        )


if __name__ == "__main__":
    main()
