---
name: replay-geometry-audit
description: Use this skill when analyzing SGFR feature geometry, SVD energy, replay exemplar selection, prototype drift, feature margins, class separability, or correlations between geometry and BWT.
---

Analyze the mechanism only after metric and leakage checks are clean.

Required workflow:

1. Locate stored features, per-class buffers, SVD bases, logits, or saved
   evaluation artifacts.
2. Compute per-class spectral energy captured by rank k.
3. Compare replay prototypes against full-task prototypes when both are
   available.
4. Estimate class margins for old tasks before and after later training.
5. Correlate per-task BWT with buffer coverage, SVD energy, prototype distance,
   and final task accuracy.
6. Separate classifier refinement effects from representation-quality effects.

Expected explanation pattern:

- SGFR can improve BWT when old task features remain linearly separable but the
  classifier was under-trained at the diagonal checkpoint.
- Task-balanced replay keeps old task gradients active instead of letting
  large-vocabulary tasks dominate the replay distribution.
- Spectral replay can preserve high-variance class directions, which improves
  gradient estimates for the old classifier rows.
- Accuracy can improve at the same time when replay reduces old-class boundary
  drift without substantially harming new-class fitting.

