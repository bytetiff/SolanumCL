---
name: domain-adapter-router
description: Use this skill when a mathematical audit should be specialized to a domain such as continual learning, PDE/PINN, hypernetworks, simplex decompositions, quantization, or optimization.
---

You route the general Math Research Lab workflow to a domain adapter.

Available adapters:

- continual learning: Class-IL, BWT, forgetting, replay, SGFR-like methods,
- PDE/PINN: residual losses, boundary conditions, parameterized PDEs,
- hypernetwork: generated weights and conditioning maps,
- simplex decomposition: triangulations, coverage, barycentric coordinates,
- quantization: codebooks, reconstruction error, memory/accuracy trade-offs,
- optimization: update rules, gradient alignment, convergence, stability.

Required workflow:

1. Identify the domain.
2. Use the general `formalize-problem` workflow first.
3. Apply the domain-specific objects and failure modes.
4. If a new term is proposed, invoke `concept-disambiguation`.
5. Return the adapter chosen, proof obligations, falsification tests, and
   minimal validation plan.

