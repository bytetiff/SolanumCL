---
name: hypernetwork-adapter
description: Use this adapter with Math Research Lab when analyzing hypernetworks, generated parameters, task-conditioned networks, or mappings from problem parameters to model weights.
---

Apply the general audit protocol to hypernetwork claims.

Domain objects:

- conditioning variable,
- target model parameter space,
- hypernetwork map,
- generated weights,
- downstream loss,
- regularity or smoothness constraint.

Required checks:

1. Define the domain and codomain of the hypernetwork.
2. Check dimensionality and parameter-count claims.
3. Distinguish interpolation across conditions from extrapolation.
4. Test smoothness or discontinuity in generated weights.
5. Verify whether the hypernetwork improves optimization, compression,
   generalization, or adaptation speed.

