# Alternative Hypotheses Protocol

Generate alternative hypotheses only after judging the current claim. The goal
is not brainstorming. The goal is to find explanations that could make the
current interpretation weaker, narrower, or unnecessary.

For each alternative hypothesis, state:

```text
weakness addressed
alternative hypothesis
difference from the current hypothesis
minimum decisive experiment
falsifying result
type: methodological | diagnostic | theoretical | metric-level | protocol-level
```

## Required Alternative Classes

Always consider at least one alternative from each class when applicable.

`Metric-level`: the result may follow from a definition, decomposition, or
averaging rule.

`Protocol-level`: the result may follow from task order, evaluation mask,
checkpoint timing, or class-incremental restrictions.

`Optimization-level`: the result may follow from additional updates,
undertraining, learning-rate schedule, or replay ratio.

`Data-level`: the result may follow from class imbalance, coverage, leakage,
duplicates, or split construction.

`Mechanism-level`: a different mechanism may produce the same observable.

`Novelty-level`: the proposed concept may be a useful diagnostic but not a new
mechanism.

## Ranking Rule

Rank next experiments by expected information gain:

```text
score = discrimination_power + falsification_power + mechanism_visibility
        - cost - implementation_risk
```

The best experiment is the one most likely to distinguish competing
hypotheses, not the one most likely to improve the method.

## Example Alternative Ideas

`Calibrated diagonal protocol`: replace the original diagonal with a calibrated
diagonal measured after short replay-only head adjustment. This tests whether
the original result is inflated by an underestimated diagonal.

`Margin-flip decomposition`: decompose the first improvement into examples
whose margin changes sign after replay. This tests whether the improvement is
really a boundary-crossing mechanism.

`Gradient-alignment buffer criterion`: evaluate buffers by similarity to the
full old-data gradient, not only by final accuracy. This tests whether buffer
selection improves the relevant optimization direction.

`Low-margin coverage objective`: select buffer examples that approximate
near-boundary examples rather than high-variance or representative examples.

`Retention-after-correction metric`: separate the method that creates the first
jump from the method that preserves the corrected state.

`Replay competition taxonomy`: compare replay losses that create intra-task,
old-global, or all-seen class competition.
