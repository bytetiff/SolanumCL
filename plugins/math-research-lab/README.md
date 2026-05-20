# Math Research Lab

Math Research Lab is a repo-local Codex plugin for mathematical research
audits. It is not tied to one method or metric. The plugin first converts a
research idea into precise objects, assumptions, definitions, proof
obligations, counterexamples, numerical tests, and statistical checks. It also
contains an explicit anti-substitution layer: candidate concepts must be
disambiguated against nearby known concepts before they can be used as research
framing. Domain adapters then specialize the same workflow to areas such as
continual learning, PDE/PINN, hypernetworks, quantization, simplex
decompositions, optimization, and spectral geometry.

The intended research route is:

```text
formalization -> assumptions -> proof obligations -> counterexamples
-> numerical validation -> statistical audit -> concept disambiguation
-> literature/novelty risk -> candidate concept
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
