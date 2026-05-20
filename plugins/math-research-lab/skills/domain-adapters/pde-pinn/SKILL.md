---
name: pde-pinn-adapter
description: Use this adapter with Math Research Lab when analyzing PDE solvers, PINNs, residual losses, boundary conditions, parameterized PDEs, or hybrid optimizers.
---

Apply the general audit protocol to PDE/PINN research ideas.

Domain objects:

- PDE operator,
- domain and boundary,
- initial or boundary conditions,
- residual loss,
- collocation distribution,
- neural approximation,
- optimizer,
- discretization or sampling scheme.

Required checks:

1. Define the PDE, domain, boundary conditions, and parameter regime.
2. Separate approximation error, optimization error, and discretization or
   sampling error.
3. Verify whether the claimed improvement is residual-level, solution-level, or
   generalization-level.
4. Check stability under grid changes, collocation changes, seeds, and boundary
   perturbations.
5. For hypernetwork or simplex variants, define the parameter space and
   continuity constraints between regimes.

