# Handoff: Multi-Observable BWT Diagnostics under Representation Drift

Date: 2026-06-26

Status: research concept handoff for the next project. This document is not part of the submitted Neural Networks manuscript. Treat the submitted paper as background only; the next work should stand on its own.

## 1. One-Sentence Project Definition

The next project should study how representation drift and classifier-head bias jointly distort accuracy-based backward transfer in class-incremental learning, and why a multi-metric diagnostic profile is needed to interpret BWT under frozen, partially tuned, PEFT, and end-to-end training regimes.

## 2. Core Scientific Claim

Accuracy-based BWT is underdetermined in Class-IL: the same scalar BWT value can be produced by different mixtures of representation drift, classifier-head misalignment, global class competition, margin dynamics, and confidence or calibration shifts.

The project should not be framed as "we tried end-to-end CIL." End-to-end and partial fine-tuning are experimental regimes used to expose interaction between representation changes and classifier bias.

## 3. Strongest Defensible Framing

Use this as the central framing:

> Ordinary accuracy-based BWT is insufficiently diagnostic because it compresses several distinct post-task phenomena into one scalar. A multi-observable BWT profile can expose whether a measured backward-transfer value is compatible with representation-level change, classifier-head alignment, class competition, margin movement, or confidence shifts.

Avoid claiming at the start that the profile proves causal mechanisms. The first version should present the profile as diagnostic. Causal language requires controlled interventions, such as head-only calibration with unchanged features.

## 4. Main Research Questions

1. When the backbone is frozen, partially tuned, or fully fine-tuned, do accuracy-based BWT and masked/margin/loss/representation observables tell the same story?
2. How much of the apparent BWT change is head-recoverable by post-task head-only calibration?
3. Under which regimes does positive BWT reflect classifier/head alignment rather than representation-level transfer?
4. Does the diagonal-reference problem persist in PTM/PEFT Class-IL, where the backbone may be nominally frozen but representations can change through adapters, prompts, or LoRA-like modules?
5. Which representation-geometry measurements best explain disagreement between accuracy-BWT and the rest of the diagnostic profile?

## 5. Project Components and Priorities

### Priority 1: Multi-Observable BWT under Frozen, Partial, and End-to-End Fine-Tuning

This is the scientific core.

Do not treat e2e as the contribution. The contribution is the diagnostic decomposition of BWT under interacting representation and classifier effects.

Minimum regimes:

- frozen backbone;
- last-stage fine-tuning;
- last-two-stage fine-tuning;
- full end-to-end fine-tuning.

Minimum methods:

- ER;
- DER++;
- optionally head-only post-task calibration as an intervention.

Minimum datasets:

- CIFAR-100;
- CUB-200-2011.

Add Cars/LeafNet only after the metric definitions and training stability are established.

### Priority 2: PTM/PEFT Diagnostics

This is the modern extension. Use it after the core profile is operational.

Candidate regimes:

- frozen ViT/ConvNeXt/CLIP/DINOv2 features plus linear head;
- simple adapter or LoRA branch plus head;
- optional prompt-tuning baseline if implementation cost is controlled.

The goal is not to beat SEMA, TUNA, or other PTM-CIL methods. The goal is to test whether the diagonal-reference problem persists when representation changes are produced by PEFT modules rather than full backbone updates.

Literature candidates mentioned in prior discussion:

- SEMA, CVPR 2025;
- TUNA, ICCV 2025;
- TagFex, CVPR 2025;
- CODE-CL, ICCV 2025;
- MMOT, CVPR 2026;
- EWC Done Right / EWC-DR, CVPR 2026.

These references must be verified against official proceedings before use. Do not include them in a bibliography until title, authors, venue, year, and claim support are checked.

### Priority 3: Representation Geometry and Class-Confusion Diagnostics

This is the explanatory layer. It should support the BWT profile rather than replace it.

Candidate observables:

- prototype drift;
- within-class scatter;
- between-class separation;
- class overlap;
- old-new nearest-prototype confusion;
- task-level confusion matrix;
- margin distributions;
- negative-to-positive and positive-to-negative boundary crossings;
- classifier weight norm drift;
- classifier weight cosine drift;
- feature-space drift under partial/e2e tuning.

Geometry measurements are descriptive until an intervention isolates the mechanism.

## 6. Working Notation

Let tasks be \(\mathcal{T}_0,\ldots,\mathcal{T}_{T-1}\), with class sets \(C_i\). Let \(\mathcal{Y}_{\le j}=\bigcup_{t=0}^{j} C_t\) be the seen label set after task \(j\).

Let \(f_j(x)\) be the model scores after training task \(j\), and let \(\phi_j(x)\) be the representation at the same checkpoint. In frozen-feature regimes, \(\phi_j=\phi\). In partial/e2e regimes, \(\phi_j\) may change with \(j\).

The standard accuracy matrix is

\[
R_{i,j}^{acc}
=
\frac{1}{|\mathcal{D}^{test}_i|}
\sum_{(x,y)\in\mathcal{D}^{test}_i}
\mathbf{1}
\left\{
\arg\max_{c\in\mathcal{Y}_{\le j}} f_j(x)_c = y
\right\}.
\]

The ordinary accuracy-based BWT is

\[
BWT^{acc}
=
\frac{1}{T-1}
\sum_{i=0}^{T-2}
\left(
R_{i,T-1}^{acc}-R_{i,i}^{acc}
\right).
\]

The diagnostic profile should be defined as

\[
\mathcal{P}_{BWT}
=
\left(
BWT^{acc},
BWT^{masked},
BWT^{gap},
BWT^{margin},
BWT^{loss},
BWT^{repr}
\right).
\]

Important caution: do not claim that

\[
BWT^{acc} = BWT^{masked} + BWT^{gap}
\]

is automatically valid. That equality requires a precise accounting definition of the masked reference and gap reference. Use it only after the algebra has been checked.

Safer working form:

\[
BWT^{acc}
=
BWT^{masked\text{-}ref}
+
\Delta^{gap\text{-}ref},
\]

where both terms are explicitly defined from the same accuracy matrix indices and aggregation convention.

## 7. Candidate Metric Definitions

### 7.1 Masked Accuracy

For task \(i\) evaluated after task \(j\), define task-masked prediction:

\[
\hat{y}^{masked}_{j,i}(x)
=
\arg\max_{c\in C_i} f_j(x)_c.
\]

Then

\[
R_{i,j}^{masked}
=
\frac{1}{|\mathcal{D}^{test}_i|}
\sum_{(x,y)\in\mathcal{D}^{test}_i}
\mathbf{1}
\left\{
\hat{y}^{masked}_{j,i}(x)=y
\right\}.
\]

Candidate masked BWT:

\[
BWT^{masked}
=
\frac{1}{T-1}
\sum_{i=0}^{T-2}
\left(
R_{i,T-1}^{masked}-R_{i,i}^{masked}
\right).
\]

Interpretation boundary: masked accuracy removes global inter-task class competition. It does not prove that representation learning improved or degraded.

### 7.2 Gap Component

For a fixed task/checkpoint pair:

\[
G_{i,j}
=
R_{i,j}^{masked}-R_{i,j}^{acc}.
\]

Candidate BWT-like gap change:

\[
BWT^{gap}
=
\frac{1}{T-1}
\sum_{i=0}^{T-2}
\left(
G_{i,T-1}-G_{i,i}
\right).
\]

Interpretation boundary: this is an accounting observable for class-competition change. It is not a mechanism by itself.

### 7.3 Margin Component

For an example \((x,y)\) from task \(i\) at checkpoint \(j\), define global margin:

\[
m_{j}(x,y)
=
f_j(x)_y
-
\max_{c\in\mathcal{Y}_{\le j}, c\ne y} f_j(x)_c.
\]

Candidate task-level mean margin:

\[
M_{i,j}
=
\frac{1}{|\mathcal{D}^{test}_i|}
\sum_{(x,y)\in\mathcal{D}^{test}_i}
m_j(x,y).
\]

Candidate margin-BWT:

\[
BWT^{margin}
=
\frac{1}{T-1}
\sum_{i=0}^{T-2}
\left(
M_{i,T-1}-M_{i,i}
\right).
\]

Use both mean margin and sign-crossing rates:

- negative-to-positive crossing;
- positive-to-negative crossing;
- net crossing.

### 7.4 Loss / Confidence Component

Use NLL or cross-entropy on task \(i\) at checkpoint \(j\):

\[
L_{i,j}^{NLL}
=
\frac{1}{|\mathcal{D}^{test}_i|}
\sum_{(x,y)\in\mathcal{D}^{test}_i}
-\log
\frac{\exp(f_j(x)_y)}
{\sum_{c\in\mathcal{Y}_{\le j}}\exp(f_j(x)_c)}.
\]

Because lower loss is better, define either a negative loss shift or keep the sign explicit:

\[
BWT^{loss}
=
\frac{1}{T-1}
\sum_{i=0}^{T-2}
\left(
L_{i,i}^{NLL}-L_{i,T-1}^{NLL}
\right).
\]

Positive \(BWT^{loss}\) then means improved NLL.

### 7.5 Representation Component

Several candidates are possible. The first implementation should use at least two so that the project does not depend on a single geometric proxy.

Candidate A: prototype drift.

\[
\mu_{c,j}
=
\frac{1}{|\mathcal{D}_{c}^{test}|}
\sum_{(x,y)\in\mathcal{D}_{c}^{test}}
\phi_j(x),
\quad y=c.
\]

\[
D_{c}^{repr}(i\rightarrow T-1)
=
\|\mu_{c,T-1}-\mu_{c,i}\|_2.
\]

Candidate B: within-task separability.

Use a ratio such as between-class prototype distance divided by within-class scatter. Define carefully before use.

Candidate C: frozen linear-probe separability.

Train a probe on frozen features from checkpoint \(j\) under a fixed protocol. This is more expensive but can be more interpretable than raw distance drift.

Interpretation boundary: representation drift is not automatically representation forgetting. A representation can move while preserving or improving separability.

## 8. Diagnostic Interventions

### 8.1 Head-Only Calibration

Use head-only calibration as an intervention, not as the central method claim.

Protocol:

1. Save checkpoint after task \(i\).
2. Freeze representation parameters.
3. Optimize only classifier head on allowed training-side replay/current data.
4. Measure change in \(R^{acc}\), margin, NLL, and gap.
5. Restore or separately store calibrated head depending on whether this is diagnostic-only or method mode.

Supported interpretation:

- If head-only calibration improves accuracy/margins while representation metrics are unchanged, then a head-recoverable component exists.

Unsupported interpretation without more evidence:

- The full BWT effect is caused by head bias.

### 8.2 Representation-Controlled Comparison

For e2e regimes, compare:

- original checkpoint representation \(\phi_i\);
- final representation \(\phi_{T-1}\);
- same head on changed representation where possible;
- retrained head on fixed representation where possible.

This is the cleanest way to separate representation drift from classifier-score changes, but it may require careful engineering.

## 9. Expected Diagnostic Patterns

### Pattern A: Head-Bias-Dominated Apparent Transfer

\[
BWT^{acc} > 0,
\quad
BWT^{repr}\approx 0,
\quad
BWT^{gap} \text{ changes strongly}.
\]

Interpretation: apparent transfer is compatible with classifier/head or class-competition effects.

### Pattern B: Representation-Level Forgetting

\[
BWT^{acc} < 0,
\quad
BWT^{repr} < 0,
\quad
BWT^{margin} < 0.
\]

Interpretation: forgetting is compatible with degraded representation or separability. Causal claims require intervention.

### Pattern C: Confidence Shift Without Accuracy Shift

\[
BWT^{acc}\approx 0,
\quad
BWT^{loss}\ne 0.
\]

Interpretation: accuracy is stable but confidence/calibration changed.

### Pattern D: Masked/Global Disagreement

\[
BWT^{masked}\not\approx BWT^{acc}.
\]

Interpretation: global class competition changes the apparent BWT conclusion.

## 10. Minimal Experimental Plan

### Stage 0: Metric Plumbing

Goal: implement and validate all metrics on existing frozen-feature runs before any new training.

Tasks:

- recompute ordinary \(BWT^{acc}\);
- compute \(BWT^{masked}\);
- compute \(BWT^{gap}\);
- compute margin means and crossing rates;
- compute NLL-based BWT;
- compute prototype drift where multiple checkpoints/features exist.

Stop condition: all metrics can be recomputed from saved run artifacts with a single script and a documented schema.

### Stage 1: Small E2E Pilot

Datasets:

- CIFAR-100;
- maybe CUB-200 after CIFAR stabilizes.

Methods:

- ER;
- DER++.

Regimes:

- frozen;
- last-stage tuning;
- full e2e.

Seeds:

- 3 seeds for pilot.

Stop condition: the BWT profile differs across regimes or the project is narrowed due to instability.

### Stage 2: Controlled Representation/Head Separation

Add:

- head-only calibration after tasks;
- representation drift metrics;
- fixed-head/fixed-representation probes if feasible.

Stop condition: demonstrate at least one case where \(BWT^{acc}\) alone gives an ambiguous or misleading interpretation relative to the profile.

### Stage 3: PEFT Extension

Add one simple PEFT baseline:

- adapter, LoRA, or prompt-style module.

Stop condition: determine whether PEFT produces the same diagnostic ambiguity as partial/e2e tuning.

## 11. Falsification Tests

### Claim: BWT is underdetermined by accuracy alone.

Predicted observation:

- same or similar \(BWT^{acc}\) values can correspond to different profiles in masked/margin/loss/repr components.

Falsifying result:

- across all tested regimes, \(BWT^{acc}\) is tightly aligned with all other observables and no additional profile component changes interpretation.

### Claim: Head-recoverable BWT component exists.

Predicted observation:

- head-only calibration changes \(R^{acc}\), margins, or NLL without changing representation metrics.

Falsifying result:

- head-only calibration consistently has negligible effect whenever representation metrics are fixed.

### Claim: Representation drift and head bias interact in e2e CIL.

Predicted observation:

- e2e/partial regimes show profile patterns not reducible to frozen-feature head alignment alone.

Falsifying result:

- e2e/partial profile changes are fully explained by the same head-only correction observed in frozen regimes.

## 12. Research Judge Assessment

### Evidence level now

Current status is concept-level:

- Multi-observable BWT: Level 1, plausible interpretation with clear operational path.
- PTM/PEFT diagnostics: Level 1, plausible extension, requires implementation and source verification.
- Geometry diagnostics: Level 1, plausible diagnostic layer, needs measured feature artifacts.

The project can reach:

- Level 2 after valid metric measurements show profile disagreement;
- Level 3 after controlled head-only and representation-regime ablations;
- Level 4 only if direct mechanism measurements predict metric changes.

### Main overclaim risks

- Treating metric decomposition as a causal mechanism.
- Claiming representation forgetting from prototype drift alone.
- Claiming PEFT generality from one adapter baseline.
- Claiming novelty before literature validation.
- Writing \(BWT^{acc}=BWT^{masked}+BWT^{gap}\) before proving the accounting identity.

### Main unsupported-downgrade risks

- Do not discard APHA/head calibration entirely. It remains useful as an intervention for estimating head-recoverable effects.
- Do not avoid e2e because it is noisy. Noise is part of the reason a diagnostic profile is useful.
- Do not treat analytic/prototype classifiers as irrelevant. They may serve as contextual evidence that classifier family affects diagnostic profiles.

## 13. Alternative Hypotheses to Preserve

| Hypothesis | Type | What it explains | Decisive test |
|---|---|---|---|
| Accuracy BWT is sufficient in well-tuned e2e regimes | metric-level | Profile disagreement may be an artifact of weak training | Strong tuned e2e baselines with profile metrics |
| Profile disagreement is caused by class imbalance rather than head bias | protocol-level | Gap/margin shifts may follow memory imbalance | Balanced replay and class-balanced evaluation |
| NLL/margin changes reflect calibration only, not separability | diagnostic | Loss shifts can occur without decision changes | Compare margin sign crossings and ECE/NLL |
| Prototype drift is benign coordinate drift | representation-level | Features move but separability is preserved | Alignment-invariant separability/probe tests |
| APHA effect is extra optimization exposure | optimization-level | Head-only improvement may not be diagnostic-specific | Fixed-step and random-step post-task controls |

## 14. Implementation Notes for This Repository

Likely reusable components:

- ER/DER++ training code under `src/trainers/`;
- replay/head-calibration logic from the submitted work;
- scripts under `scripts/train/` and `scripts/analysis/`;
- result aggregation under `reports/runs/`.

Needed new components:

- checkpointed feature extraction per task for e2e runs;
- metric script for BWT profile;
- representation drift script;
- margin/NLL extraction script;
- consistent artifact schema for per-task logits/features/labels;
- config layer for frozen/partial/e2e regimes;
- small PEFT branch only after core metrics are stable.

Do not modify the submitted paper snapshot. Create new project notes, configs, and result folders.

## 15. Recommended File/Artifact Structure

Suggested new folders:

```text
research_notes/next_project/
  concept.md
  metric_definitions.md
  falsification_tests.md
  literature_todo.md

configs/bwt_profile/
  cifar100_frozen.yaml
  cifar100_last_stage.yaml
  cifar100_e2e.yaml

scripts/analysis/bwt_profile/
  compute_bwt_profile.py
  compute_margin_profile.py
  compute_representation_drift.py
  validate_metric_identities.py

reports/bwt_profile/
  pilot/
  aggregate/
  figures/
```

## 16. First Concrete Next Steps

1. Write exact metric definitions in a separate note and verify algebraic consistency.
2. Build `compute_bwt_profile.py` for existing frozen-feature artifacts.
3. Add unit tests for metric indexing and aggregation.
4. Run a CIFAR-100 frozen baseline to confirm reproduction.
5. Add a CIFAR-100 last-stage tuning pilot.
6. Compare profile disagreement before planning CUB/Cars/LeafNet.
7. Only then add PEFT.

## 17. Stop Conditions

Continue the project if at least one of the following is observed:

- similar \(BWT^{acc}\) values produce different diagnostic profiles;
- head-only intervention changes accuracy/margins/NLL without representation change;
- partial/e2e tuning changes representation observables in ways not visible from accuracy BWT;
- PEFT produces profile disagreement similar to e2e or partial tuning.

Pause or narrow the project if:

- e2e training is unstable enough that metrics are dominated by optimization failure;
- profile components are redundant across all regimes;
- artifact schema cannot preserve logits/features/checkpoints needed for diagnostics.

## 18. Candidate Titles

- Multi-Observable Backward Transfer Diagnostics for Class-Incremental Learning
- Disentangling Backward Transfer under Representation Drift and Classifier Bias
- When Accuracy-Based BWT Is Not Enough: A Diagnostic Profile for Class-Incremental Learning
- Representation Drift, Classifier Bias, and the Ambiguity of Backward Transfer

## 19. Recommended Central Contribution Wording

Use this wording as the initial target:

> We study the ambiguity of accuracy-based backward transfer in class-incremental learning when representation drift and classifier-head bias coexist. Instead of replacing BWT with a single alternative metric, we introduce a multi-observable diagnostic profile that reports accuracy, masked accuracy, class-competition gap, margin movement, loss/confidence change, and representation geometry. The profile is evaluated across frozen, partially tuned, and end-to-end regimes, with head-only calibration used as an intervention for estimating the head-recoverable component.

## 20. What Not To Do

- Do not make APHA v2 the main story before the diagnostic profile is established.
- Do not claim causal mechanisms from metric disagreement alone.
- Do not introduce too many PTM/PEFT baselines before the core metrics work.
- Do not use unverified 2025/2026 citations without checking official proceedings.
- Do not treat prototype/analytic classifiers as direct APHA hosts unless a classifier-specific alignment operator is formally defined.
- Do not compare methods only by final accuracy if the project is about metric interpretation.

