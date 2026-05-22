import argparse
import json
from pathlib import Path


LEVELS = {
    0: "unsupported speculation",
    1: "plausible interpretation",
    2: "correlational evidence",
    3: "controlled ablation evidence",
    4: "mechanistic measurement",
    5: "replicated mechanism",
}

KIND_DEFAULT_LEVEL = {
    "speculation": 0,
    "candidate concept": 1,
    "mechanistic explanation": 1,
    "empirical fact": 2,
    "metric result": 2,
    "controlled ablation": 3,
    "mechanistic measurement": 4,
    "replication": 5,
    "theoretical claim": 0,
    "implementation detail": 1,
}

VALID_DIRECTIONS = {
    "supporting",
    "neutral",
    "missing",
    "contradictory",
    "artifact-risk",
}


def confidence(level):
    if level >= 4:
        return "high"
    if level == 3:
        return "medium"
    if level >= 1:
        return "low"
    return "unsupported"


def load_items(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(obj, list):
        return {"claim": "", "items": obj}
    if "items" not in obj:
        obj["items"] = []
    return obj


def item_level(item):
    raw_level = item.get("level")
    if isinstance(raw_level, int):
        return max(0, min(5, raw_level))
    kind = str(item.get("type", item.get("kind", ""))).lower()
    return KIND_DEFAULT_LEVEL.get(kind, 1)


def evidence_direction(item):
    raw = str(item.get("direction", item.get("evidence_direction", ""))).lower().strip()
    if raw in VALID_DIRECTIONS:
        return raw
    if item.get("contradictory") is True:
        return "contradictory"
    if item.get("missing") is True:
        return "missing"
    if item.get("artifact_risk") is True:
        return "artifact-risk"
    evidence = str(item.get("evidence", "")).strip()
    return "supporting" if evidence else "missing"


def adjusted_confidence(level, direction):
    if direction == "contradictory":
        return "actively weakened"
    if direction == "missing":
        return "not yet supported"
    if direction == "artifact-risk":
        return "artifact risk"
    return confidence(level)


def render_markdown(obj):
    lines = []
    claim = obj.get("claim", "")
    lines.append("# Evidence Scorecard")
    lines.append("")
    if claim:
        lines.append(f"Claim: {claim}")
        lines.append("")
    lines.append("| Statement | Type | Level | Evidence Strength | Direction | Confidence | Risk |")
    lines.append("|---|---|---:|---|---|---|---|")
    levels = []
    directions = {}
    for item in obj.get("items", []):
        level = item_level(item)
        direction = evidence_direction(item)
        levels.append(level)
        directions[direction] = directions.get(direction, 0) + 1
        statement = str(item.get("statement", "")).replace("|", "\\|")
        kind = str(item.get("type", item.get("kind", ""))).replace("|", "\\|")
        risk = str(item.get("risk", "")).replace("|", "\\|")
        lines.append(
            f"| {statement} | {kind} | {level} | {LEVELS[level]} | {direction} | "
            f"{adjusted_confidence(level, direction)} | {risk} |"
        )
    lines.append("")
    if levels:
        min_level = min(levels)
        mean_level = sum(levels) / len(levels)
        lines.append(f"Minimum evidence level: {min_level} ({LEVELS[min_level]})")
        lines.append(f"Mean evidence level: {mean_level:.2f}")
        lines.append("Evidence directions: " + ", ".join(
            f"{key}={value}" for key, value in sorted(directions.items())
        ))
    else:
        lines.append("No evidence items provided.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Build an evidence scorecard for a research claim JSON file.")
    parser.add_argument("path", help="JSON file with claim and items.")
    parser.add_argument("--json", action="store_true", help="Emit normalized JSON instead of Markdown.")
    args = parser.parse_args()

    obj = load_items(args.path)
    if args.json:
        for item in obj.get("items", []):
            level = item_level(item)
            direction = evidence_direction(item)
            item["level"] = level
            item["evidence_strength"] = LEVELS[level]
            item["evidence_direction"] = direction
            item["confidence"] = adjusted_confidence(level, direction)
        print(json.dumps(obj, indent=2, ensure_ascii=False))
    else:
        print(render_markdown(obj))


if __name__ == "__main__":
    main()
