import argparse
import json
from pathlib import Path


DEFAULT_WEIGHTS = {
    "explains_observed": 2.0,
    "distinguishes_alternatives": 2.0,
    "direct_evidence": 2.0,
    "falsifiability": 1.5,
    "simplicity": 1.0,
    "scope": 1.0,
    "artifact_risk": -2.0,
    "missing_evidence": -1.5,
}


def load_hypotheses(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(obj, list):
        return obj
    return obj.get("hypotheses", [])


def score(hypothesis, weights):
    total = 0.0
    parts = {}
    for key, weight in weights.items():
        value = hypothesis.get(key, 0)
        if isinstance(value, bool):
            value = 1 if value else 0
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        part = weight * value
        parts[key] = part
        total += part
    return total, parts


def main():
    parser = argparse.ArgumentParser(description="Compare alternative research hypotheses.")
    parser.add_argument("path", help="JSON file with a hypotheses array.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = []
    for hypothesis in load_hypotheses(args.path):
        total, parts = score(hypothesis, DEFAULT_WEIGHTS)
        rows.append({
            "name": hypothesis.get("name", "unnamed"),
            "score": total,
            "verdict": hypothesis.get("verdict", ""),
            "decisive_test": hypothesis.get("decisive_test", ""),
            "parts": parts,
        })
    rows.sort(key=lambda row: row["score"], reverse=True)

    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    print("# Hypothesis Comparison")
    print("")
    print("| Rank | Hypothesis | Score | Verdict | Decisive Test |")
    print("|---:|---|---:|---|---|")
    for rank, row in enumerate(rows, start=1):
        name = str(row["name"]).replace("|", "\\|")
        verdict = str(row["verdict"]).replace("|", "\\|")
        test = str(row["decisive_test"]).replace("|", "\\|")
        print(f"| {rank} | {name} | {row['score']:.2f} | {verdict} | {test} |")


if __name__ == "__main__":
    main()
