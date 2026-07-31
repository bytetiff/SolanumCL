# Handoff: BWT decomposition and post-task head alignment

## Current objective

The project is no longer centered on one named replay method. The current claim is broader:

```text
In frozen-feature Class-IL, standard BWT can be inflated by an underestimated
diagonal R[i,i] caused by classifier-head misalignment. A short post-task
classifier-head alignment can reduce this diagonal bias under memory constraints.
```

Spectral, random, k-center, and DER++ replay are now treated as memory
instantiations for the same diagnostic question.

## Core mathematical pieces

Standard BWT for task `i`:

```math
BWT_i = R_{T,i} - R_{i,i}.
```

Introduce calibrated diagonal:

```math
R^{cal}_{i,i}.
```

Then:

```math
BWT_i =
(R^{cal}_{i,i}-R_{i,i})
+
(R_{T,i}-R^{cal}_{i,i}).
```

Define:

```math
D_i = R^{cal}_{i,i}-R_{i,i}
```

and:

```math
BWT^{cal}_i = R_{T,i}-R^{cal}_{i,i}.
```

So:

```math
BWT_i = D_i + BWT^{cal}_i.
```

This part is algebraic and method-independent.

The mechanism is measured with global margin:

```math
m(z,y)=s_y(z)-\max_{c\ne y}s_c(z).
```

Samples crossing:

```math
m_{before}(z,y)<0
\quad\rightarrow\quad
m_{after}(z,y)>0
```

explain gains in `R_cal`.

## Adaptive alignment model

Post-task head alignment is modeled as early stopping on the memory-constrained head objective:

```math
\mathcal E(K)
\approx
\rho^{2K}M
+
(1-\rho^K)^2V.
```

This gives:

```math
K^\star
\approx
\frac{1}{\eta\lambda_{\mathrm{eff}}}
\log\left(1+\frac{M}{V}\right).
```

Since `M` and `V` are not directly observed, the practical gate uses:

```math
G_i = R^{masked}_{i,i}-R_{i,i}.
```

Bounded adaptive rule:

```math
K_i
=
\left\lceil
K_{\max}
\cdot
\operatorname{clip}
\left(
\frac{G_i-\tau_{low}}{\tau_{high}-\tau_{low}},
0,
1
\right)
\right\rceil.
```

Current defaults:

```text
Kmax = 100
tau_low = 10 pp
tau_high = 35 pp
```

These are justified in:

```text
research_notes/obsidian/sgfr_bwt_experiment/11_Оптимальное_число_шагов_head_alignment.md
```

In particular, for ConvNeXt-Tiny:

```math
D(K)\approx 21.04e^{-0.0151K}
```

and:

```math
D(K)\le5
\Rightarrow
K\approx95,
```

so the nearest tested value is `K=100`.

## Most important completed experiments

File:

```text
reports/sgfr-bwt-analysis/replay_head_alignment_ablation.md
```

Shared protocol:

```text
Dataset: Seq-CIFAR-100
Budget: 50 per class
Epochs: 20
Runs: 5
Replay loss scope: old
New loss scope: task
R_cal: 200 steps
```

Matrix:

```text
Replay selection:
  random
  kcenter
  spectral_weighted

Alignment:
  baseline
  halign50
  halign100
  adaptive100
```

### ConvNeXt-Tiny result

| Selection | Baseline Avg | Best Avg | Baseline D | Best/halign D | Interpretation |
|---|---:|---:|---:|---:|---|
| random | 69.25 | 70.31 | +18.97 | +3.58 | alignment helps without SGFR |
| kcenter | 66.74 | 66.89 | +8.35 | +2.38 | alignment reduces D, weak accuracy gain |
| spectral_weighted | 69.20 | 69.86 | +21.04 | +3.71/+4.27 | alignment helps SGFR memory too |

Best ConvNeXt-Tiny rows:

```text
random + halign100:             Avg Acc=70.31, FM=9.42, D=+3.58
spectral_weighted + adaptive100 Avg Acc=69.86, FM=9.31, D=+4.27, mean K=77.92
spectral_weighted + halign100:  Avg Acc=69.84, FM=9.59, D=+3.71
```

### Swin-T result

The full Swin-T replay/head-alignment ablation also completed successfully.

| Selection | Baseline Avg | Best Avg | Baseline D | Best/halign D | Interpretation |
|---|---:|---:|---:|---:|---|
| random | 68.01 | 68.30 | +18.06 | +1.48 | adaptive alignment gives best Avg Acc and cleans D |
| kcenter | 64.78 | 65.52 | +6.31 | +1.85 | fixed halign50 is best; alignment helps weak memory |
| spectral_weighted | 67.31 | 67.98 | +20.74 | +2.91 | halign50 is best; adaptive cleans D but is slightly worse |

Best Swin-T rows:

```text
random + adaptive100:           Avg Acc=68.30, FM=11.87, D=+1.48, mean K=77.56
kcenter + halign50:             Avg Acc=65.52, FM=11.31, D=+1.85
spectral_weighted + halign50:   Avg Acc=67.98, FM=11.16, D=+2.91
spectral_weighted + adaptive100 Avg Acc=67.78, FM=11.84, D=+1.56, mean K=81.36
```

Main conclusion:

```text
Post-task head alignment is not tied to spectral replay selection.
It reduces diagonal correction across random, k-center, and spectral memories,
and this now holds for both ConvNeXt-Tiny and Swin-T.
```

This supports the broader claim:

```text
The observed BWT anomaly can be caused by recoverable classifier-head
misalignment, not by a peculiarity of one buffer-selection rule.
```

## Important interpretation rule

Do not optimize or advertise ordinary `BWT` as the target.

After alignment, ordinary `BWT` often decreases or becomes negative because the underestimated diagonal is corrected. This is expected and should not be treated as failure.

Primary metrics:

```text
Avg Acc
FM
D
BWT_cal
net crossing
mean effective K
```

Secondary metric:

```text
ordinary BWT
```

## Current next step

The completed ConvNeXt-Tiny and Swin-T ablations are now consolidated into one combined table in:

```text
reports/sgfr-bwt-analysis/replay_head_alignment_ablation.md
```

The report also includes a retention-aware best-alignment table selected by:

```text
Avg Acc - FM
```

It also includes paired deltas against the matching baseline, matched by `run_id`:

```text
Delta Avg Acc
Delta FM
Delta D
Delta BWT_cal
Delta Net crossing
```

The next decision is whether ResNet-50 is worth the same 7-8 hour replay/head-alignment matrix. It should be run only if we need a third architecture for the paper claim.

Before ResNet-50, the more important methodological check is the leakage-safe adaptive gate.

## Leakage-safe adaptive gate audit

Adaptive head alignment can be interpreted as a method only if the gate does not use test-set diagnostics.

Current implementation supports two sources:

```text
head_alignment_gap_source=test   diagnostic/oracle-style gate
head_alignment_gap_source=train  leakage-safe gate from current-task train features
```

The train-source branch computes strict and masked accuracy directly from extracted train features before post-task alignment:

```text
src/trainers/sgfr_cifar100_trainer.py::_evaluate_head_features_for_gap
```

New audit runner:

```text
scripts/experiment/run_cifar100_adaptive_gap_source_audit.ps1
```

New audit summarizer:

```text
scripts/analysis/summarize_adaptive_gap_source_audit.py
```

Current preliminary report:

```text
reports/sgfr-bwt-analysis/adaptive_gap_source_audit.md
```

The audit is now complete for `convnext_tiny` and `swin_t` with `spectral_weighted`.

Key results:

| Backbone | Gap source | Avg Acc | FM | D | BWT_cal | Mean K |
|---|---|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | test | 69.86 +/- 0.36 | 9.31 +/- 0.49 | +4.27 +/- 0.38 | -10.35 +/- 0.39 | 77.92 +/- 0.86 |
| ConvNeXt-Tiny | train | 70.08 +/- 0.28 | 9.05 +/- 0.36 | +3.85 +/- 0.29 | -10.26 +/- 0.41 | 78.08 +/- 0.85 |
| Swin-T | test | 67.78 +/- 0.20 | 11.84 +/- 0.48 | +1.56 +/- 0.31 | -12.73 +/- 0.21 | 81.36 +/- 2.09 |
| Swin-T | train | 68.01 +/- 0.16 | 11.91 +/- 0.31 | +1.56 +/- 0.26 | -12.77 +/- 0.37 | 82.48 +/- 0.91 |

Paired train-minus-test deltas:

| Backbone | Delta Avg Acc | Delta FM | Delta D | Delta BWT_cal | Delta mean K |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | +0.22 +/- 0.50 | -0.26 +/- 0.52 | -0.42 +/- 0.40 | +0.09 +/- 0.54 | +0.16 +/- 0.51 |
| Swin-T | +0.23 +/- 0.29 | +0.07 +/- 0.53 | +0.00 +/- 0.53 | -0.04 +/- 0.49 | +1.12 +/- 1.30 |

Interpretation:

```text
The train-derived gate closely tracks the diagnostic test-derived gate.
For CIFAR-100 ConvNeXt-Tiny and Swin-T, adaptive100 can be treated as leakage-safe under the current protocol.
```

Recommended command:

```powershell
.\scripts\experiment\run_cifar100_adaptive_gap_source_audit.ps1 `
  -Python .\venv\Scripts\python.exe `
  -Runs 5 `
  -Backbones convnext_tiny,swin_t `
  -Strategies spectral_weighted `
  -GapSources test,train `
  -Device xpu `
  -LogLevel normal
```

The `test` branch should resume existing runs. The `train` branch should create:

```text
reports/runs/cifar100_replay_halign_convnext_tiny_spectral_weighted_adaptive100_gsrctrain
reports/runs/cifar100_replay_halign_swin_t_spectral_weighted_adaptive100_gsrctrain
```

Success condition was met:

```text
train-source Mean K, D, Avg Acc, and FM are close to test-source values.
```

Optional command:

```powershell
.\scripts\experiment\run_cifar100_replay_head_alignment_ablation.ps1 `
  -Python .\venv\Scripts\python.exe `
  -Runs 5 `
  -Backbone resnet50 `
  -Strategies random,kcenter,spectral_weighted `
  -Modes baseline,halign50,halign100,adaptive100 `
  -Device xpu `
  -LogLevel normal
```

Current limitation:

```text
The combined report currently covers ConvNeXt-Tiny and Swin-T.
ResNet-50 has not yet been run through the same full replay/head-alignment matrix.
```

## Files added for this stage

Experiment runner:

```text
scripts/experiment/run_cifar100_replay_head_alignment_ablation.ps1
```

Summarizer:

```text
scripts/analysis/summarize_replay_head_alignment_ablation.py
```

Current report:

```text
reports/sgfr-bwt-analysis/replay_head_alignment_ablation.md
```

Dataset split diagrams:

```text
reports/sgfr-bwt-analysis/figures_dataset_splits/
```

Mathematical note:

```text
research_notes/obsidian/sgfr_bwt_experiment/11_Оптимальное_число_шагов_head_alignment.md
```

## Dataset status

Prepared datasets:

```text
CIFAR-100
LeafNet
CUB-200-2011
Stanford Cars
```

Fine-grained onboarding:

```text
src/data/finegrained_cil.py
scripts/train/train_sgfr_finegrained.py
```

Current dataset split summary:

| Dataset | Classes | Tasks | Split |
|---|---:|---:|---|
| CIFAR-100 | 100 | 10 x 10 | official train/test |
| LeafNet | folder-derived | 14 semantic tasks | 80/10/10 stratified |
| CUB-200-2011 | 200 | 10 x 20 | official train/test |
| Stanford Cars | 196 | 14 x 14 | internal stratified from labeled train |

Cars caveat:

```text
Official test labels are absent locally, so Cars uses internal stratified split
from cars_train with split_seed=42.
```

## What not to claim

Do not claim:

```text
Boundary-Spectral Replay Selection is a universally better replay strategy.
```

Do not claim:

```text
Head alignment universally improves every architecture and every dataset.
```

Do claim cautiously:

```text
R_cal reveals diagonal underestimation.
Post-task head alignment reduces this bias across multiple replay memories.
The effect is currently validated on ConvNeXt-Tiny and Swin-T.
```

## Missing before a strong paper claim

The current evidence is good enough for the diagnostic claim, but not yet enough for a broad method claim.

Required gaps:

```text
1. Third-backbone decision:
   ConvNeXt-Tiny and Swin-T are now in one reproducible table.
   Decide whether ResNet-50 is needed for the paper claim.

2. Leakage-safe adaptive gate:
   If adaptive K uses test-set masked/global gap, it is diagnostic only.
   For a deployable method claim, the gate must use train/buffer-derived gap.

3. Statistical comparison:
   Paired per-run deltas are now reported.
   Bootstrap confidence intervals or permutation tests are still needed for paper-grade significance.

4. Non-SGFR framing:
   The current ablation already covers random and kcenter memories.
   A stronger paper can add a prototype/NCM-style memory control.

5. Multi-dataset validation:
   CUB-200-2011 and Stanford Cars are onboarded, but the full head-alignment
   claim has not yet been validated there.
```

## Possible paper framing

Strong title direction:

```text
Rethinking Backward Transfer in Frozen-Feature Class-Incremental Learning
```

Method phrase:

```text
diagnostic post-task classifier alignment
```

or:

```text
memory-constrained post-task head alignment
```

Avoid making SGFR the center of the paper. SGFR is the discovery context and one memory instantiation.

## LLM transfer note

The mathematical core is transferable if the LLM setup has:

```text
frozen or mostly frozen representation
finite label set / routing choices / intent classes
trainable classifier or router head
memory-constrained post-task correction
```

Cleanest LLM test:

```text
small frozen LLM encoder -> embedding -> incremental intent classifier
```

Avoid starting with open-ended generative continual learning. It adds too many confounds.

## Direct baselines

First non-SGFR readout control is now implemented:

```text
scripts/analysis/evaluate_cifar100_ncm.py
```

It evaluates frozen-feature NCM on Seq-CIFAR-100 using the same task split and R-matrix summary format.

First ConvNeXt-Tiny and Swin-T runs:

```text
method: frozen-feature NCM
metric: cosine
prototype source: full current-task train set
prototype transform: eval
ConvNeXt-Tiny: Avg Acc 65.74, BWT -10.70, FM 10.70, mean gap 14.85 pp
Swin-T:        Avg Acc 63.29, BWT -10.99, FM 10.99, mean gap 15.70 pp
```

Saved:

```text
reports/runs/ncm_cifar100_convnext_tiny_cosine_protoeval_smoke/ncm_cifar100_convnext_tiny_cosine_protoeval_results.json
reports/runs/ncm_cifar100_swin_t_cosine_protoeval_smoke/ncm_cifar100_swin_t_cosine_protoeval_results.json
reports/sgfr-bwt-analysis/ncm_direct_baseline.md
```

Interpretation: NCM is not a memory-matched replay competitor, because it stores
one mean vector per class. It is a classifier/readout control. The useful signal
is that the masked-global gap remains visible even without a replay-trained
linear head, so global cross-class competition is not only an artifact of one
replay head.

## Literature-baseline measurement started

The next comparison layer should use direct baselines from the current
literature list. The first such baseline is FeCAM.

FeCAM CIFAR-100 diagnostic support is implemented in:

```text
scripts/train/train_fecam_cifar100.py
src/trainers/fecam_cifar100_trainer.py
src/trainers/fecam_leafnet_trainer.py
```

New FeCAM diagnostic fields:

```text
masked_diagonal
diagonal_gap
mean_diagonal_gap
protocol_fingerprint
D = null
BWT_cal = null
net_crossing = null
calibration_status = not_applicable_non_linear_mahalanobis_ncm
```

The null calibrated metrics are intentional: FeCAM is a Mahalanobis/prototype
NCM classifier, not a replay-trained linear head, so forcing `R_cal` would change
the method family instead of diagnosing the original method.

FeCAM full result:

```text
FeCAM CIFAR-100, ConvNeXt-Tiny frozen features, 5 runs
Avg Acc = 72.58 +/- 0.11
BWT     = -8.60 +/- 0.10
FM      = 8.60 +/- 0.10
Gap     = 11.55 +/- 0.18
```

Saved:

```text
reports/runs/fecam_cifar100_diag/run_01_result.json
reports/runs/fecam_cifar100_diag/run_02_result.json
reports/runs/fecam_cifar100_diag/run_03_result.json
reports/runs/fecam_cifar100_diag/run_04_result.json
reports/runs/fecam_cifar100_diag/run_05_result.json
reports/runs/fecam_cifar100_diag/fecam_cifar100_results.json
reports/runs/fecam_cifar100_diag_smoke/run_01_result.json
reports/runs/fecam_cifar100_diag_smoke/fecam_cifar100_results.json
```

Detailed baseline plan:

```text
reports/sgfr-bwt-analysis/literature_baseline_measurement_plan.md
```

Second local literature baseline is also measured:

```text
GACL
scripts/train/train_gacl_cifar100.py
src/trainers/gacl_cifar100_trainer.py
```

GACL full result:

```text
GACL CIFAR-100, ConvNeXt-Tiny frozen features, 5 runs
Avg Acc = 72.05 +/- 0.05
BWT     = -11.31 +/- 0.08
FM      = 11.31 +/- 0.08
Gap     = 11.45 +/- 0.10
```

Saved:

```text
reports/runs/gacl_cifar100_diag/run_01_result.json
reports/runs/gacl_cifar100_diag/run_02_result.json
reports/runs/gacl_cifar100_diag/run_03_result.json
reports/runs/gacl_cifar100_diag/run_04_result.json
reports/runs/gacl_cifar100_diag/run_05_result.json
reports/runs/gacl_cifar100_diag/gacl_cifar100_results.json
```

Current direct-baseline table:

| Method | Classifier/readout | Runs | Avg Acc | FM | BWT | Mean gap | Calibrated metrics |
|---|---|---:|---:|---:|---:|---:|---|
| FeCAM | Mahalanobis/prototype NCM | 5 | 72.58 +/- 0.11 | 8.60 +/- 0.10 | -8.60 +/- 0.10 | 11.55 +/- 0.18 | N/A |
| GACL | analytic ridge linear readout | 5 | 72.05 +/- 0.05 | 11.31 +/- 0.08 | -11.31 +/- 0.08 | 11.45 +/- 0.10 | N/A |
| DER++ | replay-trained linear head | 5 | 71.90 +/- 0.30 | 9.07 +/- 0.25 | -5.65 +/- 0.33 | 17.39 +/- 0.38 | D=+4.23 +/- 0.38; BWT_cal=-10.30 +/- 0.28; net=+4.23 +/- 0.38 |

DER++ result:

```text
DER++ CIFAR-100, ConvNeXt-Tiny frozen features, 5 runs
Avg Acc      = 71.90 +/- 0.30
BWT          = -5.65 +/- 0.33
FM           = 9.07 +/- 0.25
Mean gap     = 17.39 +/- 0.38
D            = +4.23 +/- 0.38
BWT_cal      = -10.30 +/- 0.28
Net crossing = +4.23 +/- 0.38
```

Interpretation:

```text
DER++ is the first direct replay baseline outside the spectral/random/k-center
memory ablation where R_cal is valid. The replay-only calibration corrects a
moderate diagonal underestimation, but the residual BWT_cal remains clearly
negative. This supports the paper claim that ordinary BWT must be decomposed
before interpreting it as backward transfer.
```

Next candidate from the literature list:

```text
LACL, if implemented locally, or a careful external comparison table if not.
CeCR is useful later for replay-selection comparison, but it is less direct
for the classifier-head alignment diagnostic.
```
