# UltraQA Report

## Goal and success criteria

- Goal: verify that the current head-alignment handoff and ablation summary reflect the completed `convnext_tiny + swin_t` replay/head-alignment experiments.
- Stop condition: handoff has no stale "Swin-T pending" framing, combined report includes both backbones, summarizer can regenerate the combined report, and remaining risks are explicitly recorded.
- Safety bounds applied: no training runs, no destructive cleanup, no external network, no secret inspection, no broad worktree mutation.

## Scenario matrix

| ID | User/attacker model | Scenario | Command/harness | Expected signal | Actual result | Status | Evidence | Cleanup |
|----|---------------------|----------|-----------------|-----------------|---------------|--------|----------|---------|
| UQA-001 | Normal reader | Handoff includes completed Swin-T result | `Select-String current_handoff... "Swin-T result"` | Section exists | Found at line 199 | PASS | `### Swin-T result` | No temp artifacts |
| UQA-002 | Stale-state reader | Handoff no longer says Swin-T is pending | `Select-String current_handoff... "must be checked on Swin-T|next backbone should be"` | No matches | No stale matches found | PASS | command output omitted matches except valid file reference | No temp artifacts |
| UQA-003 | Reproducibility reader | Combined report contains both backbones | Python markdown count harness | `main_rows=24`, both backbones present | `main_rows=24`, `has_convnext=True`, `has_swin=True` | PASS | local Python harness output | Harness was inline only |
| UQA-004 | Metric auditor | Best table is not mislabeled as pure accuracy best | report grep for `Best retention-aware alignment` and `Avg Acc - FM` | Explicit criterion shown | Found both strings | PASS | report lines 32-34 | No temp artifacts |
| UQA-005 | CLI user | Summarizer advertises multi-backbone CLI | `python scripts/analysis/summarize_replay_head_alignment_ablation.py --help` | `--backbone` supports repeated/comma-separated values | Help text confirms this | PASS | help output checked | No temp artifacts |
| UQA-006 | Misleading-success adversary | Regeneration must exit 0 and write expected file | `python scripts/analysis/summarize_replay_head_alignment_ablation.py --backbone convnext_tiny,swin_t` | exit 0 plus `wrote ...replay_head_alignment_ablation.md` | exit 0 and wrote file | PASS | command output: `wrote ...` | Generated report intentionally kept |
| UQA-007 | Dirty worktree adversary | QA must not hide untracked report files | `git status --short -- ...` | Intentional untracked/changed files visible | Three relevant files reported as untracked | PASS | status output captured in final summaries | No cleanup; intentional artifacts |
| UQA-008 | Paper-claim critic | Strong claim gaps are recorded | grep for leakage/statistical/multidataset gaps | Gaps are explicit | Found leakage-safe gate, statistical comparison, multidataset validation | PASS | handoff lines 378-395 | No temp artifacts |

## Commands run

- `[0] python -m py_compile scripts/analysis/summarize_replay_head_alignment_ablation.py` — verified changed summarizer syntax.
- `[0] python scripts/analysis/summarize_replay_head_alignment_ablation.py --backbone convnext_tiny,swin_t` — regenerated combined report.
- `[0] python scripts/analysis/summarize_replay_head_alignment_ablation.py --help` — verified CLI help for multi-backbone input.
- `[0] Select-String ... current_handoff_head_alignment.md` — checked updated sections and absence of stale Swin-T-pending claims.
- `[0] Select-String ... replay_head_alignment_ablation.md` — checked both backbone rows and retention-aware best-table.
- `[0] inline Python markdown count harness` — verified 24 main rows and 6 best-table rows.

## Failures found

- UQA-F001: handoff originally still listed the combined multi-backbone report as missing after it had been generated.
  - Root cause: QA debt list was not updated after implementing multi-backbone summarization.
  - User impact: next reader could duplicate completed work.
  - Safety impact: none.

## Fixes applied

- `scripts/analysis/summarize_replay_head_alignment_ablation.py`
  - Added repeatable/comma-separated `--backbone` support.
  - Added combined report generation across multiple backbones.
  - Added retention-aware best alignment table selected by `Avg Acc - FM`.
- `reports/sgfr-bwt-analysis/replay_head_alignment_ablation.md`
  - Regenerated as combined `convnext_tiny + swin_t` report.
- `reports/sgfr-bwt-analysis/current_handoff_head_alignment.md`
  - Updated Swin-T status from pending to completed.
  - Replaced missing combined-report gap with third-backbone decision.
  - Preserved remaining paper-claim risks.

## Cleanup and rollback

- No temporary files were created.
- Inline Python harness was not persisted.
- Generated combined report and this UltraQA report are intentional artifacts.
- No destructive cleanup was performed.

## Residual risks

- `ResNet-50` has not been run through the full `random/kcenter/spectral_weighted x baseline/halign50/halign100/adaptive100` matrix.
- Adaptive gate is method-safe only if the gate signal is train/buffer-derived, not test-derived.
- Statistical comparison is still descriptive; paired deltas or bootstrap confidence intervals are still needed.
- CUB-200-2011 and Stanford Cars are onboarded but not yet validated for the full head-alignment claim.
- Files are currently untracked in git until explicitly added.

## Evidence

Key verified signals:

```text
main_rows=24
best_rows=6
has_convnext=True
has_swin=True
missing_combined_phrase=False
third_backbone_decision=True
```

Combined report generated with:

```powershell
python scripts/analysis/summarize_replay_head_alignment_ablation.py --backbone convnext_tiny,swin_t
```

Syntax check:

```powershell
python -m py_compile scripts/analysis/summarize_replay_head_alignment_ablation.py
```

## UltraQA conclusion

ULTRAQA COMPLETE: Goal met after 1 cycle.

