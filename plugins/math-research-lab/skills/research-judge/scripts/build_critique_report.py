import argparse
from pathlib import Path


REPORT_TEMPLATE = """# Research Judge Report

## 1. Central Claim

{claim}

## 2. Claim Decomposition

| Statement | Type | Evidence | Evidence Direction | Confidence | Risk |
|---|---|---|---|---|---|
| {claim_table} | | | | | |

## 3. Evidence That Must Be Preserved

List the evidence that every revised interpretation must still explain.

## 4. Proponent Case

State the strongest evidence for the claim.

## 5. Judge Critique

State concrete objections only. Do not use generic skepticism.

## 6. Arbiter Decision

State which objections are justified and which are unsupported downgrades.

## 7. Strongest Defensible Version

State the strongest precise claim that the current result appears to seek.

## 8. Overclaim Risk

State what must not be claimed unless additional evidence is added.

## 9. Alternative Explanations

1. Protocol artifact.
2. Optimization or exposure artifact.
3. Metric or averaging artifact.
4. Known mechanism under a new name.
5. Data or implementation artifact.

## 10. Missing Evidence

Name the measurements needed to move the claim from plausible to supported. Separate missing evidence from evidence against.

## 11. Downgrade Ledger

| Original Claim | Downgraded Claim | Reason | Evidence Basis | Missing Test | Alternative Explanation | Justified? |
|---|---|---|---|---|---|---|

## 12. Decisive Tests

Rank experiments by their ability to distinguish the preferred hypothesis from alternatives.

## 13. New Research Directions

Propose alternatives only after the current claim has been audited.

## 14. Verdict

Choose one: supported, weakly supported, diagnostic only, promising but unproven, likely artifact, rejected.

The verdict `likely artifact` requires a named artifact channel and supporting evidence. The verdict `rejected` requires contradictory evidence or a failed decisive test.

## 15. Recommended Next Action

Choose one: keep and strengthen, weaken wording, split into two claims, run decisive ablation, pivot to a better hypothesis, discard.
"""


def compact(text):
    return " ".join(text.strip().split())


def main():
    parser = argparse.ArgumentParser(description="Create a Research Judge report skeleton.")
    parser.add_argument("--claim", required=True)
    parser.add_argument("--evidence-file", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    claim = compact(args.claim)
    report = REPORT_TEMPLATE.format(
        claim=claim,
        claim_table=claim.replace("|", "\\|"),
    )

    if args.evidence_file:
        evidence = args.evidence_file.read_text(encoding="utf-8-sig", errors="ignore").strip()
        if evidence:
            report += "\n\n## Source Evidence Notes\n\n"
            report += evidence
            report += "\n"

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(args.output)
    else:
        print(report)


if __name__ == "__main__":
    main()
