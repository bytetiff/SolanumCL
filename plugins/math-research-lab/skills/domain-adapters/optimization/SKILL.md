---
name: optimization-adapter
description: Use this adapter with Math Research Lab when analyzing optimizers, convergence claims, gradient alignment, curvature, stability, or hybrid optimization schedules.
---

Apply the general audit protocol to optimization claims.

Domain objects:

- objective function,
- parameter space,
- update rule,
- gradient estimator,
- step-size schedule,
- curvature or conditioning assumptions,
- convergence metric.

Required checks:

1. State whether the claim is about convergence, speed, stability, or final
   quality.
2. Identify smoothness, convexity, bounded variance, or gradient-alignment
   assumptions.
3. Search for failure cases with ill-conditioning or conflicting gradients.
4. Use finite-difference checks for gradient expressions when possible.
5. Validate claims across seeds and hyperparameter perturbations.

