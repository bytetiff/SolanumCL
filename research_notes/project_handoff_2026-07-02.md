# Project Handoff — 2026-07-02

**Read this before trusting `MEMORY.md` → `project_current_state.md`.** That memory (last written ~66 days ago) still frames the project as an "ICDM 2026" paper about SGFR with a headline positive-BWT result. That framing is **superseded**. See the correction note below.

---

## 1. Current true status: what was actually submitted

- **Title:** "A Calibrated-Diagonal Analysis of Backward Transfer in Class-Incremental Learning"
- **Venue:** *Neural Networks* (Elsevier)
- **Submitted:** 2026-06-24
- **Authors:** Maksim Alekseenko (corresponding, North-Caucasus Federal University), Pavel Lyakhov
- **Source of truth:** `paper/elsevier_cas/main.tex` (working LaTeX) and `paper/submission_snapshot_2026-06-24/` (frozen snapshot — MANIFEST + checksums, **do not modify**)

### Core contribution

1. A **calibrated-diagonal / masked-global-gap diagnostic** for Class-IL: it decomposes the standard BWT metric to separate genuine backward transfer from an artifact where diagonal accuracy `R_{i,i}` is artificially depressed relative to what a brief head-only refit would recover.
2. **APHA (Adaptive Post-task Head Alignment)** — a new method, evaluated with ER and DER++ over 5 runs on CIFAR-100, CUB-200-2011, Stanford Cars, and LeafNet-CIL (frozen ConvNeXt-Tiny features). Baselines compared: Weight Alignment, BiC, NCM, FeCAM, RanPAC.
3. **Reported gains:** APHA improves accuracy by 0.24–5.54pp and reduces the masked-global gap by 2.73–31.15pp across configurations.

### The key reframing (why this matters)

The calibrated-diagonal analysis (see `research_notes/concept_registry/calibrated_diagonal_bwt_decomposition.md`) shows that **SGFR's celebrated positive BWT is largely an artifact**, not true backward transfer: after calibrating the diagonal accuracy via a brief head-only refit, SGFR's residual BWT is near zero or negative on both LeafNet-CIL and CIFAR-100. This directly contradicts the old memory's headline claim ("SGFR — единственный метод с положительным BWT"). Do not repeat that claim as a positive result without this caveat.

---

## 2. Correction note for memory

`MEMORY.md` → `project_current_state.md` (type: project, ~66 days old) describes:
- An "ICDM 2026" SGFR paper as the target venue/paper — **wrong**, the actual submission is the calibrated-diagonal/APHA paper above, submitted to *Neural Networks*.
- SGFR's positive BWT as a clean positive result — **incomplete**, now shown to be mostly a diagonal-calibration artifact.

Everything else in that memory (file paths for SGFR trainers, buffer implementation, hardware notes on Intel Arc B580/XPU) is still accurate as a description of the SGFR codebase, just outdated as the project's current narrative. Recommend updating or superseding that memory file to point here.

---

## 3. Method / baseline inventory

All methods below share a frozen-backbone (ConvNeXt-Tiny, ImageNet-pretrained) feature-replay protocol; most have per-dataset trainer variants (`_cifar100`, `_finegrained`, `_leafnet`).

| Method | What it is | Location |
|---|---|---|
| SGFR / SGFR-A | Spectral-Geometric Feature Replay; buffer selection via SVD-subspace fit + geometric diversity, log-proportional budget; SGFR-A adds adaptive rank + whitened geometry | `src/trainers/sgfr_*.py`, `src/models/sgfr_buffer.py` |
| CECR | Feature replay with class-focused sampling and class-mean pruning | `src/trainers/cecr_*.py`, `cecr_common.py` |
| CODA-Prompt | ViT CODA-Prompt rehearsal-free baseline | `src/models/coda_prompt.py`, `src/trainers/codap_*.py` |
| CWD | Class-balanced feature replay with stored teacher logits (feature-protocol adaptation, no data-free image inversion) | `src/trainers/cwd_*.py`, `cwd_common.py` |
| EASE | EASE-style adapter baseline | `src/trainers/ease_*.py` |
| GACL | GACL baseline | `src/trainers/gacl_*.py` |
| DER++ | Dark Experience Replay++ ; `derpp_head_alignment.py` adds adaptive head-alignment tied to representation gap | `src/trainers/derpp_*.py` |
| ER | Experience Replay, reuses DER++ protocol machinery | `src/trainers/er_trainer.py` |
| FeCAM | Frozen-backbone Mahalanobis/NCM classifier | `src/trainers/fecam_*.py` |
| AdaGauss | Frozen-backbone Gaussian adaptation | `src/trainers/adagauss_leafnet_trainer.py` |
| RanPAC | Random-projection + analytic ridge classifier | `src/evaluators/ranpac.py` |
| Weight Alignment | Post-training FC-weight correction ("Maintaining Discrimination and Fairness in CIL") | `src/trainers/weight_alignment.py` |
| BiC | Bias-correction for trainable linear Class-IL heads | `src/trainers/bias_correction.py` |
| Naive FT / Joint | Lower/upper-bound baselines | `src/trainers/naiveft_*.py`, `train_joint_leafnet.py` |
| EWC / LwF / iCaRL | Via Mammoth library integration (not vendored; outputs land in `reports/mammoth/`) | `mammoth_integration/` |

`tests/` covers CECR, CWD, DER++ head alignment, ER protocol, finegrained CIL datasets, frozen-feature NCM, RanPAC, SGFR buffer selection, train logger, bias correction, weight alignment — i.e. these are the actively-maintained/tested modules.

---

## 4. Datasets / protocols

- **LeafNet-CIL** — 88 classes, 14 tasks, tomato-disease-focused (stress test for heterogeneous CIL).
- **Seq-CIFAR-100** — 100 classes, 10 tasks, standard CL benchmark for cross-checking findings.
- **Finegrained CIL** — CUB-200-2011, Stanford Cars (`src/data/finegrained_cil.py`).
- All share the frozen ConvNeXt-Tiny backbone + feature-replay protocol rather than raw-image replay.

Note: the root `README.md` still documents an older PlantVillage/PlantDoc/TomatoVillage (PV/PD/TV) three-stage pipeline (`configs/stage1_*`, `scripts/train/train_stage*.py`, `src/trainers/trainer.py`) with an "SGFR v2" and an in-development "SGFR-SP" (spectral projection of weights) variant. This looks like an earlier/parallel line of work from before the CIL-benchmark generalization (LeafNet/CIFAR-100/finegrained) — worth clarifying with the user whether it's still active or superseded.

---

## 5. File map

- `scripts/train/` — one trainer-launch script per method × dataset, plus `train_stage1..3*.py` (older PV/PD/TV pipeline).
- `scripts/experiment/` — `run_all_experiments.py`, `run_experiment.py`, `compare_replay_strategies.py`, plus PowerShell audit/sweep scripts for CIFAR-100 (adaptive-gap source audit, replay/head-alignment ablations, SGFR architecture/boundary/task-order audits & sweeps).
- `scripts/analysis/` (~50 files) — SGFR ablation/BWT-mechanism analysis, margin-source & RCal boundary audits, inference benchmarking, table builders, NCM/linear-probe/RanPAC evaluators, CLE/confusion/anisotropy/spatial-variance metrics, plotting (BWT heatmaps, R-matrix, method comparisons, ICDM figures), t-SNE buffer visualization.
- `reports/` — `ablation/`, `anisotropy/`, `paired_apha_stats/`, `sgfr-bwt-analysis/`, `icdm-2026/` (legacy figure set), `principal_angles/`, `spatial_variance/`, `plots/`, `runs/`, `mammoth/` (Mammoth-library outputs, no vendored `src/mammoth`).
- `research_notes/` — `next_project_handoff_multi_observable_bwt.md` (follow-on project spec), `concept_registry/calibrated_diagonal_bwt_decomposition.md` (core finding), `literature/`, `proofs/` (boundary/spectral replay selection theory, calibrated-diagonal theorem), `obsidian/sgfr_bwt_experiment/`.
- `paper/` — `draft.md`, `cover_letter.*`, `highlights.*`, `elsevier_cas/` (LaTeX build: `main.tex`, `references.bib`, figures, build README), `submission_snapshot_2026-06-24/` (frozen, do not edit).
- `docs/PROJECT_STRUCTURE_AND_SGFR.md` — SGFR/SGFR-A method spec, still accurate as method documentation, just not the paper's current framing.
- `tests/` — unit tests for the actively-maintained modules listed in §3.

---

## 6. Open items (from `next_project_handoff_multi_observable_bwt.md`)

The follow-on project — a **multi-observable BWT diagnostic profile** (masked accuracy, gap, margin, loss/NLL, representation drift) to disentangle representation drift from classifier-head bias in Class-IL — is scoped but **only at concept stage**:

- Needs metric-computation scripts for the additional observables.
- Needs CIFAR-100 pilot runs.
- Needs head-only calibration ablations.
- Later: PEFT extension.
- Also flagged: verify all 2025/2026 citations before reuse elsewhere (some are unverified).
- SGFR's positive BWT should not be claimed as true backward transfer without further boundary-crossing/gradient-similarity tests vs. random/k-center buffers.

---

## 7. Repo hygiene

`git status` currently shows a large amount of **uncommitted** work: most new trainers/evaluators (CECR, CODA-Prompt, CWD, EASE, GACL, ER, RanPAC, bias correction, weight alignment), `paper/`, `research_notes/`, `tests/`, and various new `reports/*` and `scripts/*` are all untracked. Several legacy files are deleted-but-uncommitted (`docs/ADVANCED_METRICS_TABLE.md` and 7 other old docs, `tools/*.py`, `scripts/experiment/evaluate_all.py`). A deliberate commit/cleanup pass is pending — nothing was committed as part of writing this handoff.
