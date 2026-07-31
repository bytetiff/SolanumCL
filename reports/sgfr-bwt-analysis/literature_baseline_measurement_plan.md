# Literature-baseline measurement plan

## Objective

Measure the head-alignment diagnosis against direct baselines selected from the
current literature list, not against arbitrary convenience baselines.

The comparison is split into two layers:

```text
1. Method comparison:
   Avg Acc, FM, ordinary BWT, runtime, memory/prototype budget.

2. Diagnostic layer:
   R[i,i], R_masked[i,i], masked-global gap, and, only when valid,
   D, BWT_cal, and net crossing.
```

`D`, `BWT_cal`, and `net crossing` are only meaningful when the method has a
compatible linear classifier-head state that can be replay-calibrated without
changing the method class. For non-linear prototype/Mahalanobis classifiers,
these fields should be reported as not applicable rather than forced.

## Baseline shortlist

| Baseline | Source relation | Local status | Measurement role |
|---|---|---|---|
| FeCAM | exemplar-free covariance/prototype Class-IL baseline | measured | direct frozen-feature readout control |
| GACL | analytic/exemplar-free CIL line from the provided list | measured | direct analytic linear readout baseline |
| DER++ | direct replay baseline with stored logits | measured | replay baseline with valid calibrated-diagonal diagnostics |
| AMR | adaptive memory replay / bandit sampling | not implemented locally yet | candidate replay-sampling baseline; needs protocol adaptation |
| MRFA | rehearsal feature augmentation | not implemented locally yet | candidate replay-augmentation baseline; needs faithful vs proxy decision |
| LACL | locally adaptive analytic CIL, close to frozen representation correction | not implemented locally yet | important external baseline if added |
| CeCR | replay-selection baseline from the provided list | not implemented locally yet | useful later for replay buffer comparison |
| Spectral feature replay | internal replay-selection testbed | complete | memory-constrained head-alignment testbed |
| Spectral feature replay + adaptive head alignment | proposed method variant | complete on CIFAR-100 ConvNeXt/Swin | main method-side comparison |

FeCAM stays in the baseline set because it gives a strong prototype/covariance
classifier control that is close to the classifier-level correction question.

## FeCAM CIFAR-100 diagnostic run

Smoke command:

```powershell
.\venv\Scripts\python.exe scripts\train\train_fecam_cifar100.py `
  --runs 1 `
  --device xpu `
  --n-tasks 10 `
  --batch-size 128 `
  --save-dir reports\runs\fecam_cifar100_diag_smoke
```

Result:

| Method | Runs | Avg Acc | BWT | FM | Mean masked-global gap | D / BWT_cal |
|---|---:|---:|---:|---:|---:|---|
| FeCAM CIFAR-100 smoke | 1 | 72.61 | -8.52 | 8.52 | 11.51 | not applicable |
| FeCAM CIFAR-100 full | 5 | 72.58 +/- 0.11 | -8.60 +/- 0.10 | 8.60 +/- 0.10 | 11.55 +/- 0.18 | not applicable |

Saved artifacts:

```text
reports/runs/fecam_cifar100_diag_smoke/run_01_result.json
reports/runs/fecam_cifar100_diag_smoke/fecam_cifar100_results.json
reports/runs/fecam_cifar100_diag/run_01_result.json
reports/runs/fecam_cifar100_diag/run_02_result.json
reports/runs/fecam_cifar100_diag/run_03_result.json
reports/runs/fecam_cifar100_diag/run_04_result.json
reports/runs/fecam_cifar100_diag/run_05_result.json
reports/runs/fecam_cifar100_diag/fecam_cifar100_results.json
```

Interpretation:

```text
FeCAM has higher Avg Acc than the current spectral feature replay CIFAR-100 rows, but it is a
different classifier family: Mahalanobis/prototype NCM rather than a replay-
trained linear head. Therefore it is a direct method baseline for accuracy and
forgetting, but not a valid target for R_cal-style linear head decomposition.
```

Useful diagnostic signal:

```text
The masked-global gap is still visible under FeCAM: mean gap = 11.55 pp.
This supports the broader point that strict Class-IL quality is affected by
global class competition, not only by one replay-trained linear head.
```

## GACL CIFAR-100 diagnostic run

Command:

```powershell
.\venv\Scripts\python.exe scripts\train\train_gacl_cifar100.py `
  --runs 5 `
  --device xpu `
  --n-tasks 10 `
  --batch-size 128 `
  --save-dir reports\runs\gacl_cifar100_diag
```

Result:

| Method | Runs | Avg Acc | BWT | FM | Mean masked-global gap | D / BWT_cal |
|---|---:|---:|---:|---:|---:|---|
| GACL CIFAR-100 | 5 | 72.05 +/- 0.05 | -11.31 +/- 0.08 | 11.31 +/- 0.08 | 11.45 +/- 0.10 | not applicable |

Saved artifacts:

```text
reports/runs/gacl_cifar100_diag/run_01_result.json
reports/runs/gacl_cifar100_diag/run_02_result.json
reports/runs/gacl_cifar100_diag/run_03_result.json
reports/runs/gacl_cifar100_diag/run_04_result.json
reports/runs/gacl_cifar100_diag/run_05_result.json
reports/runs/gacl_cifar100_diag/gacl_cifar100_results.json
```

Interpretation:

```text
GACL is closer to a linear readout than FeCAM, but the local implementation is
analytic and stores sufficient statistics rather than replay examples. It is a
direct method baseline for accuracy/forgetting and a useful masked-global gap
control. It is not a valid R_cal target unless we add an extra replay/memory
mechanism, which would no longer be the measured GACL baseline.
```

## DER++ CIFAR-100 calibrated-diagonal run

Command:

```powershell
.\venv\Scripts\python.exe scripts\train\train_derpp_cifar100.py `
  --runs 5 `
  --device xpu `
  --n-tasks 10 `
  --buffer-size 5000 `
  --epochs 30 `
  --batch-size 64 `
  --lr 3e-4 `
  --alpha 0.5 `
  --beta 0.5 `
  --calibrate-diagonal `
  --calibration-steps 200 `
  --save-dir reports\runs\derpp_cifar100_diag
```

Result:

| Method | Runs | Avg Acc | BWT | FM | Mean masked-global gap | D | BWT_cal | Net crossing |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DER++ CIFAR-100 | 5 | 71.90 +/- 0.30 | -5.65 +/- 0.33 | 9.07 +/- 0.25 | 17.39 +/- 0.38 | +4.23 +/- 0.38 | -10.30 +/- 0.28 | +4.23 +/- 0.38 |

Saved artifacts:

```text
reports/runs/derpp_cifar100_diag/run_01_result.json
reports/runs/derpp_cifar100_diag/run_02_result.json
reports/runs/derpp_cifar100_diag/run_03_result.json
reports/runs/derpp_cifar100_diag/run_04_result.json
reports/runs/derpp_cifar100_diag/run_05_result.json
reports/runs/derpp_cifar100_diag/derpp_cifar100_rcal200_results.json
```

Interpretation:

```text
DER++ is the first measured direct replay baseline in this set where calibrated
diagonal diagnostics are valid. It has a replay buffer and a trainable linear
head, so temporary replay-only head calibration measures the same phenomenon as
in the spectral/random/k-center replay ablations.

The diagonal correction is real but moderate: D = +4.23 pp. After cleaning the
diagonal, BWT_cal = -10.30 pp, so the residual effect is ordinary forgetting
rather than positive backward transfer. Net crossing matches D almost exactly,
which supports the margin-crossing interpretation of R_cal.
```

## Current direct-baseline comparison

| Method | Classifier/readout | Runs | Avg Acc | FM | BWT | Mean gap | Calibrated metrics |
|---|---|---:|---:|---:|---:|---:|---|
| FeCAM | Mahalanobis/prototype NCM | 5 | 72.58 +/- 0.11 | 8.60 +/- 0.10 | -8.60 +/- 0.10 | 11.55 +/- 0.18 | N/A |
| GACL | analytic ridge linear readout | 5 | 72.05 +/- 0.05 | 11.31 +/- 0.08 | -11.31 +/- 0.08 | 11.45 +/- 0.10 | N/A |
| DER++ | replay-trained linear head | 5 | 71.90 +/- 0.30 | 9.07 +/- 0.25 | -5.65 +/- 0.33 | 17.39 +/- 0.38 | D=+4.23 +/- 0.38; BWT_cal=-10.30 +/- 0.28; net=+4.23 +/- 0.38 |

Both baselines show a non-trivial masked-global gap near `11.5 pp`, even though
neither is the spectral replay testbed. DER++ shows a larger gap and allows a
valid calibrated-diagonal decomposition. Together these results support the
claim that the masked/global discrepancy is a general Class-IL readout
phenomenon, not only an artifact of one replay-selection rule.

## Remaining measurements

For every next baseline, the minimum required table is:

| Method | Dataset | Backbone/readout | Runs | Avg Acc | FM | BWT | Gap | D | BWT_cal | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|

Use `N/A` for `D` and `BWT_cal` when the classifier is not a compatible linear
head.

Next candidates from the literature list:

```text
1. AMR: relevant adaptive replay-sampling baseline.
   Caveat: the original AMR framing treats replay sampling as adaptive under
   abundant memory / limited compute. A local fixed-buffer version would be an
   AMR-inspired sampler unless the full protocol is reproduced.

2. MRFA: relevant rehearsal augmentation baseline.
   Caveat: faithful MRFA augments intermediate layer features of a trainable
   network. A frozen-final-feature implementation would be an MRFA-inspired
   feature augmentation proxy, not the original method.

3. LACL / GACL-style analytic methods: most directly related to frozen
   representation and classifier-level correction, but calibrated replay
   diagnostics are usually N/A without replay examples and a trainable head.

4. CeCR: useful later for replay-selection comparison, but less direct for the
   calibrated-diagonal claim.

5. DPTA: useful as PTM-based CIL background, but likely requires a different
   adapter/prototype implementation path.
```

## AMR/MRFA implementation decision

AMR and MRFA are important enough to mention explicitly, but they should not be
added as casual one-line baselines.

| Method | Faithful implementation | Local controlled proxy | R_cal compatibility |
|---|---|---|---|
| AMR | adaptive sampling from a large/available memory pool via bandit-style replay policy | adaptive sampler over the existing fixed replay buffer | yes, if the measured model remains a trainable global linear head |
| MRFA | all-layer rehearsal feature augmentation during deep network training | final-feature adversarial/rehearsal augmentation during replay-head training | yes for the proxy; partially valid for faithful deep training, but interpretation mixes head and representation changes |

Recommended next measurement order:

```text
1. Implement ER/reservoir as the minimal named replay baseline if it is needed
   for reviewer familiarity.
2. Implement AMR-inspired fixed-buffer adaptive sampler for a controlled local
   comparison.
3. Implement MRFA-inspired final-feature replay augmentation only if clearly
   labeled as a proxy.
4. Treat faithful AMR/MRFA reproduction as a separate external-baseline effort,
   not as a quick extension of the current frozen-feature diagnostic protocol.
```
