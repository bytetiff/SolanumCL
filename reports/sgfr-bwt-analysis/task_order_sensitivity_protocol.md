# Task-order sensitivity audit for CIFAR-100 BWT experiments

Status: protocol prepared, experiments not yet run.

Date: 2026-05-26.

## Purpose

The current CIFAR-100 evidence for `boundary_spectral` was obtained with one task order:

```text
class_order = sequential
task_order  = sequential_fine_labels
backbone    = convnext_tiny
pretraining = imagenet1k
```

This is not enough to claim that the effect is order-independent. Task order changes which classes become old competitors at each stage, and therefore can change:

```text
R[i,i]
R_masked[i,i] - R[i,i]
D = R_cal[i,i] - R[i,i]
BWT_cal
net boundary crossing
forgetting
```

The goal of this audit is to test whether the `boundary_spectral` retention signal survives shuffled CIFAR-100 task orders.

## Implemented protocol support

The CIFAR-100 loader now supports:

```text
--class-order sequential
--class-order shuffled
--class-order-seed <int>
```

The protocol fingerprint records:

```text
class_order
class_order_seed
task_order
task_class_ids
task_raw_class_ids
```

This makes shuffled-order results non-interchangeable with sequential-order results.

For shuffled orders, CIFAR-100 raw fine labels are remapped to dense classifier labels in task order. For example, if the first raw task is:

```text
raw_class_ids = [82, 36, 20, 5, 93, 16, 94, 52, 72, 90]
```

then the model-facing labels are:

```text
class_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
```

This is required because the expanding classifier head has only the classes seen so far. Raw CIFAR labels are preserved separately for provenance.

## Minimal pilot grid

Use the same shuffled order for all compared strategies.

```text
order_seed = 0, 1, 2
runs       = 3
```

Strategies:

```text
spectral_weighted
boundary_spectral, boundary_ratio=0.2
boundary_spectral, boundary_ratio=0.3
```

Fixed settings:

```text
dataset            = CIFAR-100
n_tasks            = 10
budget             = 50 per class
epochs             = 20
replay_loss_scope  = old
new_loss_scope     = task
calibrate_diagonal = true
calibration_steps  = 200
device             = xpu
```

## PowerShell commands

Prepared runner:

```powershell
.\scripts\experiment\run_sgfr_cifar100_task_order_audit.ps1 -Runs 3 -OrderSeeds 0,1,2 -Device xpu -LogLevel normal
```

This runner executes all commands below with `--resume`.

For each `order_seed`, run:

```powershell
python scripts/train/train_sgfr_cifar100.py --runs 3 --budget 50 --epochs 20 --strategy spectral_weighted --replay-loss-scope old --new-loss-scope task --calibrate-diagonal --calibration-steps 200 --n-tasks 10 --class-order shuffled --class-order-seed <seed> --device xpu --save-dir reports/runs/sgfr_cifar100_order<seed>_spectral_weighted --resume

python scripts/train/train_sgfr_cifar100.py --runs 3 --budget 50 --epochs 20 --strategy boundary_spectral --boundary-ratio 0.2 --replay-loss-scope old --new-loss-scope task --calibrate-diagonal --calibration-steps 200 --n-tasks 10 --class-order shuffled --class-order-seed <seed> --device xpu --save-dir reports/runs/sgfr_cifar100_order<seed>_boundary_spectral_r02 --resume

python scripts/train/train_sgfr_cifar100.py --runs 3 --budget 50 --epochs 20 --strategy boundary_spectral --boundary-ratio 0.3 --replay-loss-scope old --new-loss-scope task --calibrate-diagonal --calibration-steps 200 --n-tasks 10 --class-order shuffled --class-order-seed <seed> --device xpu --save-dir reports/runs/sgfr_cifar100_order<seed>_boundary_spectral_r03 --resume
```

## Main comparisons

Compare `boundary_spectral` against `spectral_weighted` within the same `class_order_seed`.

Primary metrics:

```text
Avg Acc
FM
D
BWT_cal
net boundary crossing
```

The method is supported by task-order audit only if it improves or preserves retention metrics across multiple orders without relying on larger diagonal correction \(D\).

## Interpretation rules

If the effect repeats across shuffled orders:

```text
boundary_spectral has evidence of task-order robustness.
```

If the effect appears only for sequential order:

```text
the current result is task-order-sensitive and should be reported as protocol-specific.
```

If shuffled orders reverse the effect:

```text
global boundary quota should remain a diagnostic/ablation idea, not a method claim.
```

## Architecture remains open

This protocol does not test architecture sensitivity. Current architecture scope is still:

```text
ConvNeXt-Tiny ImageNet-1k frozen feature extractor
expanding linear classifier head
```

Architecture sensitivity requires a separate feature-extractor abstraction before reliable experiments can be run.
