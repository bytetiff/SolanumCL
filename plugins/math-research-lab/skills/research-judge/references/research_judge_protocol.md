# Research Judge Protocol

Use this protocol after a result has already been formalized, measured, or
turned into a candidate concept. The judge should not make the result more
persuasive. The judge should determine what is actually supported.

## Core Question

The central question is:

```text
What exactly has been shown, what has only been made plausible, and what would
force us to abandon or weaken the interpretation?
```

## Report Procedure

Begin by naming the central claim in one sentence. If the source text contains
several claims, split them before judging.

Rewrite the claim twice. The strongest precise version is the version the
authors appear to want. The weakest defensible version is the version that
survives the current evidence.

Classify each statement as one of:

```text
empirical fact
metric result
mechanistic explanation
theoretical claim
implementation detail
speculation
candidate concept
```

For each statement, record the evidence, confidence, and main risk. Do not use
a single confidence value for the whole project if the subclaims have different
support.

Check whether the evidence distinguishes the preferred explanation from nearby
alternatives. If it does not, the verdict cannot be stronger than
`promising but unproven`.

## Evidence That Must Be Preserved

Before weakening a claim, list the evidence that the revised claim must still
explain.

The judge must not propose a weaker interpretation that ignores strong
evidence. An alternative hypothesis can weaken the preferred interpretation
only if it explains the same central observations at least as well.

## No Unsupported Downgrade Rule

The judge must not weaken, reject, or downgrade a claim using generic
skepticism.

A downgrade is valid only if it identifies at least one of the following:

1. A concrete missing measurement required by the claim type.
2. A specific alternative hypothesis that explains the same evidence.
3. A contradiction in the reported results.
4. A protocol, metric, optimization, data, or implementation artifact risk.
5. A scope mismatch between the evidence and the wording of the claim.
6. A known nearby concept that makes a novelty claim weaker.
7. A decisive experiment whose expected outcome would change the verdict.

Forbidden downgrade reasons:

- "More experiments are needed" without naming the experiment.
- "The claim may not generalize" without stating the missing scope.
- "The mechanism is not proven" without saying what measurement would prove it.
- "This may be an artifact" without naming the artifact channel.
- "This may already be known" without naming nearby concepts.
- "The evidence is insufficient" without identifying the required evidence
  level.

Every downgrade must include:

```text
downgrade target
reason
evidence or missing evidence
alternative explanation
decisive test
revised wording
```

If these fields cannot be filled, do not downgrade the claim. Mark it as
`not fully evaluated` instead.

## Missing Evidence Versus Evidence Against

Do not treat missing evidence as contradictory evidence.

Missing evidence means that the claim should receive lower confidence or a
lower evidence level. It does not mean that the claim is false.

Contradictory evidence means that a reported result, controlled ablation, or
decisive failed test actively weakens the claim.

Use this distinction in the downgrade ledger. A claim with missing mechanism
measurements may be `promising but unproven`; it should not be `rejected`
unless it contradicts evidence or fails a decisive test.

## Downgrade Justification Protocol

Before downgrading any claim, answer:

1. Which exact claim is being downgraded?
2. Is the problem missing evidence or contradictory evidence?
3. Which critique taxonomy category applies?
4. What evidence supports the downgrade?
5. What evidence still supports the original claim?
6. What alternative explanation is stronger?
7. What decisive test would restore or further weaken the claim?
8. What is the weakest defensible wording?

If these questions cannot be answered, do not downgrade the claim. Mark the
claim as `not fully evaluated`.

## Balanced Research Judgment

Use a three-part structure when the result is important or ambiguous.

`Proponent case`: state the strongest evidence for the claim and the best
version of the hypothesis.

`Judge critique`: state the strongest concrete objections using the critique
taxonomy.

`Arbiter decision`: decide which objections are valid, which objections are
unsupported skepticism, and what wording is finally justified.

## Verdict Rules

Use `supported` only when the key alternatives have been ruled out by direct
measurement or decisive ablation.

Use `weakly supported` when the claim has level 3 evidence, or multiple
consistent level 2 signals, but important alternatives remain open.

Use `diagnostic only` when the result is a useful decomposition or measurement
but not yet a mechanism.

Use `promising but unproven` when the mechanism is plausible and testable, but
the current evidence is not decisive.

Use `likely artifact` when the result can be explained by evaluation protocol,
data leakage, implementation details, or metric construction.

Use `rejected` when the evidence contradicts the claim or the claim is not
operationally defined.

The verdict `likely artifact` is forbidden unless a specific artifact channel
is identified and supported by evidence.

The verdict `rejected` is forbidden unless the claim contradicts evidence or
fails a decisive test.

## Required Checks

Check whether the result depends on a narrow protocol, metric definition,
checkpoint choice, data split, task order, seed set, or implementation detail.

Check whether a renamed effect is being presented as a new mechanism.

Check whether a metric improvement has been confused with an explanation.

Check whether the proposed mechanism predicts a measurement that has not been
collected.

Check whether the proposed decisive experiment would actually distinguish the
current hypothesis from alternatives.

## Output Discipline

Do not end with generic "more experiments are needed." Name the smallest
experiment that would most change the conclusion.

If several next experiments are possible, rank them by expected information
gain rather than by convenience.
