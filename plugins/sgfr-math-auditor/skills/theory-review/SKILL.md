---
name: theory-review
description: Use this skill when reviewing or writing the mathematical explanation for SGFR, positive BWT, frozen-backbone replay, SVD selection, or task-balanced sampling.
---

Review the theory as a sufficient-condition explanation, not as an unconditional
guarantee.

Required workflow:

1. State the exact metric definition and the relevant term in the R matrix.
2. State which assumptions are empirical and which are mathematical.
3. Avoid claiming that spectral selection always beats random replay.
4. Explain frozen features as removing representation drift from replay.
5. Explain task-balanced replay as a sampling distribution correction.
6. Explain positive BWT through continued descent on earlier-task loss, subject
   to gradient alignment and non-dominance of simultaneous new-task gradients.
7. Tie the explanation to measurable quantities: per-task BWT, SVD energy,
   prototype movement, margins, and replay sampling mass.

