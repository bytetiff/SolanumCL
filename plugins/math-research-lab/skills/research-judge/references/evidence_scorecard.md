# Evidence Scorecard

Use this scale to avoid inflating an interpretation beyond the evidence.

| Level | Name | Meaning |
|---:|---|---|
| 0 | unsupported speculation | No direct evidence or operational definition. |
| 1 | plausible interpretation | Fits the observed result but does not distinguish alternatives. |
| 2 | correlational evidence | Quantitative association supports the interpretation, but causality is open. |
| 3 | controlled ablation evidence | A targeted intervention changes the result in the predicted direction. |
| 4 | mechanistic measurement | The proposed mechanism is directly measured and predicts the metric change. |
| 5 | replicated mechanism | Evidence holds across protocols, datasets, seeds, orders, and nearby baselines. |

## Confidence Labels

Use `high` only for claims with level 4 or 5 evidence and no major open
alternative.

Use `medium` for level 3 evidence, or for level 4 evidence with a remaining
scope limitation.

Use `low` for level 1 or 2 evidence.

Use `unsupported` for level 0.

## Claim Strength Rules

A mechanism claim needs level 4 evidence or higher.

A method-comparison claim usually needs level 3 evidence across seeds and
budgets.

A novelty claim needs level 5 evidence plus literature review.

A diagnostic claim can be accepted at level 2 if it is presented only as a
measurement, not as causation.

## Evidence Direction

For each claim, classify evidence direction:

| Direction | Meaning |
|---|---|
| supporting | Evidence increases confidence in the claim. |
| neutral | Evidence is compatible with the claim but does not distinguish alternatives. |
| missing | Required evidence is absent. |
| contradictory | Evidence actively weakens the claim. |
| artifact-risk | Evidence may be explained by protocol, data, optimization, metric, or implementation artifacts. |

Do not treat missing evidence as contradictory evidence.

A claim with missing evidence should be downgraded in confidence, not rejected.

A claim should be rejected only when contradictory evidence or a decisive
failed test exists.

`likely artifact` requires `artifact-risk` plus a named artifact channel and
supporting evidence. A generic possibility of artifact is not enough.

## Downgrade Rules

The judge may downgrade a claim only to the level supported by evidence.

If there are correlations but no mechanism measurement, write:

```text
plausible / level 2, mechanism measurement missing
```

Do not write:

```text
probably false
```

If there is a controlled ablation against a subclaim, downgrade that subclaim
only. For example, an ablation against SVD-specificity weakens the
SVD-specific claim, not the whole replay or BWT decomposition claim.

## Example Calibration

```text
Metric decomposition: level 4 if recomputed from raw matrices.
Correlation between headroom and improvement: level 2.
Controlled replay ablation: level 3.
Margin-crossing measurement: level 4 if it predicts per-task accuracy jumps.
SVD-specific mechanism: level 1 until random and k-center alternatives are ruled out.
New concept claim: level 1 until it is separated from known replay and calibration effects.
```
