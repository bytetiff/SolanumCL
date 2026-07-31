# SGFR Math Auditor

This repo-local Codex plugin packages repeatable audit workflows for SGFR
experiments. It is meant to answer one question first: is the reported positive
BWT mathematically valid under the Class-IL protocol? Only after that it helps
explain why SGFR can improve backward transfer and final accuracy at the same
time.

The plugin is intentionally split into small skills:

- `bwt-audit`: reconstruct and recompute FAA, BWT, FM, and per-task transfer.
- `protocol-audit`: check task order, evaluation checkpoints, and metric
  averaging conventions.
- `leakage-audit`: look for duplicate samples, split overlap, label mapping
  errors, and replay/test overlap.
- `replay-geometry-audit`: inspect SVD energy, prototype movement, margins, and
  correlations between feature geometry and BWT.
- `theory-review`: connect the empirical checks to the frozen-feature replay
  argument used in the paper.

Typical local use:

```powershell
python plugins/sgfr-math-auditor/skills/bwt-audit/scripts/audit_bwt_matrix.py `
  artifacts/sgfr-icdm2026-artifact/reports/runs/sgfr_leafnet_psize_imgnet_ae5000
```

The scripts are deliberately conservative. They report missing evidence rather
than silently assuming that an experiment is valid.

