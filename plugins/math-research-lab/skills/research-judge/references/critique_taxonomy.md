# Critique Taxonomy

Use this taxonomy to attack a result without drifting into style review.

## Metric Substitution

A metric decomposition is presented as a mechanism. Example: a result is
described as "caused by transfer" when only a matrix identity has been shown.

Required response: separate the algebraic identity from the causal explanation.

## Correlation Substitution

A correlation is presented as evidence of causation. Example: low diagonal
accuracy correlates with later improvement, but no intervention changes the
diagonal independently.

Required response: ask for an intervention, ablation, or direct mechanism
measurement.

## Protocol Artifact

The effect may be created by the evaluation protocol, class mask, checkpoint
choice, task order, averaging rule, or seed selection.

Required response: identify the protocol variable and propose the smallest
protocol change that would falsify the interpretation.

## Optimization Artifact

The effect may come from extra optimization steps, changed learning rate,
replay ratio, batch composition, or undertrained parameters rather than the
proposed mechanism.

Required response: equalize optimization exposure or introduce a calibrated
baseline.

## Implementation Artifact

The effect may come from label mapping, leakage, duplicate examples, stale
checkpoints, inconsistent preprocessing, or different evaluators.

Required response: require raw recomputation, split checks, duplicate checks,
and evaluator parity.

## Concept Renaming

A candidate term renames a known phenomenon without adding a new operational
criterion.

Required response: require a distinction table against nearby known concepts.

## Scope Inflation

A result observed in one protocol is written as a general law.

Required response: restrict the claim to the measured protocol unless
replication exists.

## Mechanism Overreach

A plausible mechanism is stated as established without direct measurement.

Required response: downgrade to hypothesis and name the decisive measurement.

## Novelty Inflation

A useful diagnostic is presented as a new method, theory, or principle.

Required response: separate diagnostic value from novelty value.

## Unsupported Skepticism

A claim is weakened or rejected without identifying a concrete flaw, missing
measurement, alternative explanation, scope mismatch, artifact channel, nearby
known concept, or contradictory result.

Example: "The mechanism is not proven, so the claim should be rejected."

Required response: distinguish unsupported, plausible, correlational, ablated,
and mechanistically measured claims. If evidence is incomplete but consistent,
downgrade confidence rather than reject the claim. Name the smallest missing
test.

Unsupported skepticism is itself a judge error. The arbiter section must reject
unsupported objections.
