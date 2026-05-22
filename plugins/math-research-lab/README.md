# Math Research Lab

Math Research Lab is a repo-local Codex plugin for mathematical research
audits. It is not tied to one method or metric. The plugin first converts a
research idea into precise objects, assumptions, definitions, proof
obligations, counterexamples, numerical tests, and statistical checks. It also
contains an explicit anti-substitution layer: candidate concepts must be
disambiguated against nearby known concepts before they can be used as research
framing. A final judge layer then attacks the result for overclaiming,
alternative explanations, protocol artifacts, and missing decisive tests.
Domain adapters specialize the same workflow to areas such as continual
learning, PDE/PINN, hypernetworks, quantization, simplex decompositions,
optimization, and spectral geometry.

The intended research route is:

```text
formalization -> assumptions -> proof obligations -> counterexamples
-> numerical validation -> statistical audit -> concept disambiguation
-> literature/novelty risk -> candidate concept -> research judge
-> revised hypothesis / next experiments
```

For adversarial review of an already-produced result, use `research-judge`.
It should be run after analysis or concept mining, not before. The judge does
not improve prose or defend the idea. It separates what is proven, plausible,
unsupported, or likely an artifact, then ranks the next decisive experiments.
It also follows a no-unsupported-downgrade rule: skepticism must name the
specific missing measurement, alternative hypothesis, contradiction, artifact
channel, scope mismatch, or decisive test that justifies weakening the claim.

Example:

```text
Use $research-judge.

Critically evaluate the following result:
"Positive BWT in frozen-feature Class-IL is mainly caused by first-replay
margin correction."

Do not improve the writing. Judge the scientific strength of the claim. Find
alternative explanations, overclaim risks, decisive experiments, and better
research directions if the current explanation is weak.
```

Example after concept mining:

```text
Use $research-judge after $concept-miner.

The candidate concept is:
"First-replay margin correction."

Decide whether this is a genuinely useful concept, a renamed known effect, a
protocol artifact, a diagnostic metric, or an unsupported interpretation.
Return a verdict, evidence level, alternative hypotheses, and next experiments.
```

The SGFR/BWT workflow is included as the `continual-learning` domain adapter.
It should be used only after the core audit asks what is being claimed and how
the claim could be falsified.

For SGFR claims that BWT and final accuracy improve simultaneously, use
`references/sgfr_bwt_accuracy_formalization.md`. That reference separates the
metric decomposition, replay mechanism, assumptions, proof obligations, and
falsification tests. The continual-learning adapter also includes
`scripts/audit_pareto_claim.py` for checking FAA/BWT Pareto improvements from
raw Class-IL `R` matrices.

New terms are forbidden unless they have an operational definition, nearby
known concepts, a distinction table, falsification tests, minimal separating
experiments, and novelty status marked as unverified. The plugin should weaken
unclear terms to hypotheses rather than promote them to theoretical
contributions.
