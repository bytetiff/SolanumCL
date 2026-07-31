
from __future__ import annotations

import math
import sys
import time
import random as _rnd
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.cifar100_cil import (
    get_cifar100_tasks, CIFAR100_ROOT, N_CLASSES,
    make_cifar100_class_splits, make_cifar100_dense_label_map,
)
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.fecam_leafnet_trainer import _load_backbone
from src.trainers.fecam_cifar100_trainer import _extract_features_c100
from src.trainers.sgfr_cifar100_trainer import _summarize_margin_boundary_crossing
from src.trainers.derpp_leafnet_trainer import (
    FeatureReservoirBuffer, _GrowingHead,
    _train_task, _evaluate,
)
from src.trainers.derpp_head_alignment import (
    _adaptive_head_alignment_steps,
    _evaluate_head_features_detailed,
)
from src.trainers.bias_correction import (
    BiCValidationBuffer,
    apply_bic_records,
    resolve_bic_capacities,
    split_feature_holdout,
    train_bic_correction,
)
from src.trainers.weight_alignment import apply_weight_alignment

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

FEAT_DIM = 768


def make_derpp_cifar100_protocol(
    *,
    n_tasks: int,
    buffer_size: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
    alpha: float,
    beta: float,
    device: str,
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    head_alignment_steps: int = 100,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment: bool = False,
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    weight_alignment: bool = False,
    bias_correction: bool = False,
    bic_val_ratio: float = 0.1,
    bic_epochs: int = 200,
    bic_lr: float = 0.01,
    bic_batch_size: int = 128,
) -> dict:
    if adaptive_head_alignment:
        post_task_head_alignment = True
    if head_alignment_steps < 0:
        raise ValueError("head_alignment_steps must be non-negative")
    if adaptive_head_alignment and head_alignment_gap_high <= head_alignment_gap_low:
        raise ValueError("head_alignment_gap_high must be greater than head_alignment_gap_low")
    if bias_correction and weight_alignment:
        raise ValueError("BiC and weight alignment are mutually exclusive in v1")
    if bias_correction and post_task_head_alignment:
        raise ValueError("BiC and post-task head alignment are mutually exclusive in v1")
    replay_capacity, bic_val_capacity = resolve_bic_capacities(
        buffer_size,
        bias_correction,
        bic_val_ratio,
    )
    head_alignment_mode = (
        "adaptive_gap_train"
        if adaptive_head_alignment
        else ("fixed" if post_task_head_alignment else "none")
    )
    task_raw_class_ids = make_cifar100_class_splits(
        n_tasks=n_tasks,
        total_classes=N_CLASSES,
        class_order='sequential',
        class_order_seed=None,
    )
    dense_label_map = make_cifar100_dense_label_map(task_raw_class_ids)
    task_class_ids = [
        [dense_label_map[int(class_id)] for class_id in split]
        for split in task_raw_class_ids
    ]
    return {
        'method': 'derpp_cifar100',
        'dataset': 'cifar100',
        'dataset_root': str(CIFAR100_ROOT),
        'task_order': 'sequential_fine_labels',
        'class_order': 'sequential',
        'class_order_seed': None,
        'n_tasks': n_tasks,
        'classes_per_task': len(task_class_ids[0]),
        'class_count_total': N_CLASSES,
        'task_class_ids': task_class_ids,
        'task_raw_class_ids': task_raw_class_ids,
        'label_mode': 'dense_by_task_order',
        'backbone': 'convnext_tiny',
        'pretraining': 'imagenet1k',
        'feature_dim': FEAT_DIM,
        'feature_extractor': 'frozen',
        'classifier': 'growing_linear_head',
        'buffer': 'feature_reservoir_with_logits',
        'buffer_size': buffer_size,
        'replay_capacity_effective': replay_capacity,
        'n_epochs': n_epochs,
        'batch_size': batch_size,
        'lr': lr,
        'alpha': alpha,
        'beta': beta,
        'device': device,
        'calibrate_diagonal': calibrate_diagonal,
        'calibration_steps': calibration_steps if calibrate_diagonal else 0,
        'calibration_lr': (lr if calibration_lr is None else calibration_lr),
        'calibration_target': 'temporary_replay_only_linear_head',
        'post_task_head_alignment': post_task_head_alignment,
        'head_alignment_mode': head_alignment_mode,
        'head_alignment_steps': head_alignment_steps if post_task_head_alignment else 0,
        'head_alignment_lr': (
            (lr if head_alignment_lr is None else head_alignment_lr)
            if post_task_head_alignment
            else None
        ),
        'adaptive_head_alignment': adaptive_head_alignment,
        'head_alignment_gap_low': head_alignment_gap_low if adaptive_head_alignment else None,
        'head_alignment_gap_high': head_alignment_gap_high if adaptive_head_alignment else None,
        'head_alignment_gap_source': (
            'current_task_train'
            if post_task_head_alignment
            else None
        ),
        'weight_alignment': weight_alignment,
        'weight_alignment_method': (
            'cvpr2020_mean_weight_norm'
            if weight_alignment
            else None
        ),
        'weight_alignment_scope': (
            'new_class_weights_only'
            if weight_alignment
            else None
        ),
        'weight_alignment_bias': (
            'unchanged'
            if weight_alignment
            else None
        ),
        'bias_correction': bias_correction,
        'bias_correction_method': 'cvpr2019_bic' if bias_correction else None,
        'bic_val_ratio': bic_val_ratio if bias_correction else None,
        'bic_val_capacity': bic_val_capacity if bias_correction else 0,
        'bic_epochs': bic_epochs if bias_correction else 0,
        'bic_lr': bic_lr if bias_correction else None,
        'bic_batch_size': bic_batch_size if bias_correction else None,
    }


# Evaluation using _GrowingHead (Dataset-based)

@torch.no_grad()
def _evaluate_c100(
    head:       _GrowingHead,
    model:      object,
    dataset,
    device:     str,
    batch_size: int = 128,
    bic_records: Optional[Mapping[str, Mapping]] = None,
) -> float:
    if len(dataset) == 0:
        return 0.0
    feats, labels = _extract_features_c100(model, dataset, device, batch_size)
    head.eval()
    head.to(device)
    preds_list = []
    for i in range(0, feats.shape[0], 256):
        logits = head(feats[i:i+256].to(device))
        logits = apply_bic_records(logits, bic_records)
        preds_list.append(logits.argmax(dim=1).cpu())
    preds = torch.cat(preds_list)
    head.to('cpu')
    return 100.0 * (preds == labels).float().mean().item()


@torch.no_grad()
def _evaluate_c100_detailed(
    head:       _GrowingHead,
    model:      object,
    dataset,
    device:     str,
    batch_size: int = 128,
    allowed_class_ids: Optional[List[int]] = None,
    bic_records: Optional[Mapping[str, Mapping]] = None,
) -> dict:
    if len(dataset) == 0:
        return {
            'accuracy': 0.0,
            'mean_margin': 0.0,
            'positive_margin_rate': 0.0,
            'margins': [],
        }
    feats, labels = _extract_features_c100(model, dataset, device, batch_size)
    head.eval()
    head.to(device)
    preds_list = []
    margins: List[float] = []
    if allowed_class_ids is not None:
        allowed = torch.tensor(allowed_class_ids, dtype=torch.long, device=device)
        allowed_set = set(int(c) for c in allowed_class_ids)
    else:
        allowed = None
        allowed_set = None

    for i in range(0, feats.shape[0], 256):
        feats_b = feats[i:i+256].to(device)
        labels_b = labels[i:i+256].to(device)
        logits = head(feats_b)
        logits = apply_bic_records(logits, bic_records)
        if allowed is not None:
            scoped_logits = logits.index_select(1, allowed)
            scoped_pred = allowed[scoped_logits.argmax(dim=1)]
            preds_list.append(scoped_pred.cpu())
            class_scope = allowed
        else:
            preds_list.append(logits.argmax(dim=1).cpu())
            class_scope = torch.arange(logits.shape[1], device=device)

        for row, y in zip(logits, labels_b):
            y_int = int(y.item())
            if allowed_set is not None and y_int not in allowed_set:
                continue
            y_score = row[y_int]
            rivals = class_scope[class_scope != y_int]
            if rivals.numel() == 0:
                margins.append(float('inf'))
            else:
                margins.append((y_score - row.index_select(0, rivals).max()).item())

    preds = torch.cat(preds_list) if preds_list else torch.empty(0, dtype=torch.long)
    head.to('cpu')
    acc = 100.0 * (preds == labels).float().mean().item() if preds.numel() else 0.0
    finite_margins = [m for m in margins if math.isfinite(m)]
    mean_margin = sum(finite_margins) / len(finite_margins) if finite_margins else 0.0
    pos_rate = 100.0 * sum(1 for m in finite_margins if m > 0.0) / len(finite_margins) if finite_margins else 0.0
    return {
        'accuracy': acc,
        'mean_margin': mean_margin,
        'positive_margin_rate': pos_rate,
        'margins': margins,
    }


def _clone_head_state(head: _GrowingHead) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}


def _restore_head_state(head: _GrowingHead, state: Dict[str, torch.Tensor]) -> None:
    head.load_state_dict(state)


def _replay_only_calibrate_derpp_head(
    head:       _GrowingHead,
    buffer:     FeatureReservoirBuffer,
    steps:      int,
    batch_size: int,
    lr:         float,
    device:     str,
) -> None:
    if steps <= 0 or len(buffer) == 0:
        return
    head.train()
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        replay = buffer.sample(batch_size)
        if replay is None:
            continue
        feats, labels, _stored_logits = replay
        feats = feats.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = head(feats)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
    head.to('cpu')


# Main runner

def run_derpp_cifar100(
    run_id:      int   = 1,
    seed:        int   = 42,
    buffer_size: int   = 5000,
    n_epochs:    int   = 30,
    batch_size:  int   = 64,
    lr:          float = 3e-4,
    alpha:       float = 0.5,
    beta:        float = 0.5,
    device:      str   = 'xpu',
    n_tasks:     int   = 10,
    save_dir:    Optional[Path] = None,
    calibrate_diagonal: bool = False,
    calibration_steps:  int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    head_alignment_steps: int = 100,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment: bool = False,
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    weight_alignment: bool = False,
    bias_correction: bool = False,
    bic_val_ratio: float = 0.1,
    bic_epochs: int = 200,
    bic_lr: float = 0.01,
    bic_batch_size: int = 128,
    tasks_override: Optional[Sequence[Dict]] = None,
    method_name: str = 'derpp_cifar100',
    dataset_name: str = 'cifar100',
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)

    if adaptive_head_alignment:
        post_task_head_alignment = True
    if head_alignment_steps < 0:
        raise ValueError("head_alignment_steps must be non-negative")
    if adaptive_head_alignment and head_alignment_gap_high <= head_alignment_gap_low:
        raise ValueError("head_alignment_gap_high must be greater than head_alignment_gap_low")
    if bias_correction and weight_alignment:
        raise ValueError("BiC and weight alignment are mutually exclusive in v1")
    if bias_correction and post_task_head_alignment:
        raise ValueError("BiC and post-task head alignment are mutually exclusive in v1")
    head_alignment_mode = (
        'adaptive_gap_train'
        if adaptive_head_alignment
        else ('fixed' if post_task_head_alignment else 'none')
    )
    head_alignment_lr_value = lr if head_alignment_lr is None else head_alignment_lr
    replay_capacity, bic_val_capacity = resolve_bic_capacities(
        buffer_size,
        bias_correction,
        bic_val_ratio,
    )

    t_start = time.time()
    tasks   = list(tasks_override) if tasks_override is not None else get_cifar100_tasks(CIFAR100_ROOT, n_tasks=n_tasks)
    n_tasks = len(tasks)
    le      = IncrementalLabelEncoder(normalize=False)
    model   = _load_backbone(device, imagenet_only=True)
    buffer  = FeatureReservoirBuffer(capacity=replay_capacity)
    bic_val_buffer = BiCValidationBuffer(capacity=bic_val_capacity, seed=seed)

    n_first = len(tasks[0]['class_ids'])
    head    = _GrowingHead(feat_dim=FEAT_DIM, n_classes=n_first)

    T  = n_tasks
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    all_test_ds: Dict[int, object] = {}
    task_names:  List[str]         = []
    plasticity:  Dict[str, float]  = {}
    task_times:  Dict[str, float]  = {}
    task_class_ids_seen: List[List[int]] = []
    task_raw_class_ids_seen: List[List[int]] = []
    task_train_counts: List[int] = []
    task_train_used_counts: List[int] = []
    task_bic_val_counts: List[int] = []
    task_test_counts: List[int] = []
    task_masked_diagonal: Dict[str, float] = {}
    global_diagonal_gap: Dict[str, float] = {}
    task_margin_diagonal: Dict[str, float] = {}
    task_positive_margin_rate: Dict[str, float] = {}
    calibrated_diagonal: Dict[str, float] = {}
    calibrated_diagonal_gain: Dict[str, float] = {}
    calibrated_margin_crossing: Dict[str, dict] = {}
    head_alignment_records: Dict[str, dict] = {}
    weight_alignment_records: Dict[str, dict] = {}
    bic_records: Dict[str, dict] = {}

    for j, task in enumerate(tasks):
        t_task = time.time()
        name   = f'task_{j:02d}'
        task_names.append(name)
        all_test_ds[j] = task['test_ds']
        task_class_ids_seen.append([int(c) for c in task['class_ids']])
        task_raw_class_ids_seen.append([int(c) for c in task.get('raw_class_ids', task['class_ids'])])
        task_train_counts.append(len(task['train_ds']))
        task_test_counts.append(len(task['test_ds']))

        le.fit_new(task['class_names'])
        n_new = len(task['class_ids'])

        if j > 0:
            head.expand(n_new)

        print(f'\n[Run {run_id}] Task {j+1}/{T}: '
              f'classes {task["class_ids"][0]}-{task["class_ids"][-1]}  '
              f'head={head.n_classes}')

        feats, lbls = _extract_features_c100(model, task['train_ds'], device, batch_size)
        if bias_correction:
            feats, lbls, bic_feats, bic_lbls, _train_idx, _val_idx = split_feature_holdout(
                feats,
                lbls,
                bic_val_ratio,
                seed + j,
            )
            bic_val_buffer.add_batch(bic_feats, bic_lbls)
            task_bic_val_counts.append(int(bic_lbls.numel()))
            print(
                f'  bic-holdout  train={lbls.numel()}  '
                f'val_add={bic_lbls.numel()}  val_buf={len(bic_val_buffer)}/'
                f'{bic_val_capacity}'
            )
        else:
            task_bic_val_counts.append(0)
        task_train_used_counts.append(int(lbls.numel()))

        _train_task(
            head          = head,
            buffer        = buffer,
            feats         = feats,
            labels        = lbls,
            new_class_ids = task['class_ids'],
            n_epochs      = n_epochs,
            batch_size    = batch_size,
            lr            = lr,
            alpha         = alpha,
            beta          = beta,
            device        = device,
        )

        if weight_alignment:
            old_class_ids = [
                int(class_id)
                for previous_task in task_class_ids_seen[:-1]
                for class_id in previous_task
            ]
            wa_record = apply_weight_alignment(
                head,
                old_class_ids,
                task['class_ids'],
            )
            weight_alignment_records[name] = wa_record
            if wa_record.get('applied'):
                print(
                    f'  weight-align  gamma={wa_record["gamma"]:.4f}  '
                    f'old_norm={wa_record["old_norm_mean"]:.4f}  '
                    f'new_norm={wa_record["new_norm_mean_before"]:.4f}->'
                    f'{wa_record["new_norm_mean_after"]:.4f}'
                )
            else:
                print(f'  weight-align  skipped={wa_record.get("reason", "unknown")}')

        if bias_correction:
            val_feats, val_lbls = bic_val_buffer.tensors()
            seen_class_ids = [
                int(class_id)
                for seen_task_ids in task_class_ids_seen
                for class_id in seen_task_ids
            ]
            bic_record = train_bic_correction(
                head=head,
                val_features=val_feats,
                val_labels=val_lbls,
                seen_class_ids=seen_class_ids,
                new_class_ids=task['class_ids'],
                epochs=bic_epochs,
                lr=bic_lr,
                batch_size=bic_batch_size,
                device=device,
                existing_records=bic_records,
            )
            bic_records[name] = bic_record
            if bic_record.get('applied'):
                print(
                    f'  bic  alpha={bic_record["alpha"]:.4f}  '
                    f'beta={bic_record["beta"]:.4f}  '
                    f'val={bic_record["val_acc_before"]:.2f}->'
                    f'{bic_record["val_acc_after"]:.2f}%  '
                    f'n={bic_record["n_val"]}'
                )
            else:
                print(f'  bic  skipped={bic_record.get("reason", "unknown")}')

        pre_align_train_strict = _evaluate_head_features_detailed(
            head,
            feats,
            lbls,
            device,
            batch_size=256,
        )
        pre_align_train_masked = _evaluate_head_features_detailed(
            head,
            feats,
            lbls,
            device,
            batch_size=256,
            allowed_class_ids=[int(c) for c in task['class_ids']],
        )
        pre_align_train_gap = (
            pre_align_train_masked['accuracy'] - pre_align_train_strict['accuracy']
        )

        # Fill buffer AFTER training
        head.eval(); head.to(device)
        with torch.no_grad():
            logits_new = head(feats.to(device)).cpu()
        head.to('cpu')
        buffer.add_batch(feats, lbls, logits_new)

        if post_task_head_alignment:
            requested_steps = int(head_alignment_steps)
            if adaptive_head_alignment:
                effective_steps, gate_scale = _adaptive_head_alignment_steps(
                    pre_align_train_gap,
                    head_alignment_gap_low,
                    head_alignment_gap_high,
                    requested_steps,
                )
                log_mode = 'adaptive'
            else:
                effective_steps = requested_steps
                gate_scale = 1.0 if effective_steps > 0 else 0.0
                log_mode = 'fixed'
            head_alignment_records[name] = {
                'mode': head_alignment_mode,
                'requested_max_steps': requested_steps,
                'effective_steps': effective_steps,
                'gate_scale': round(float(gate_scale), 6),
                'gap_low': head_alignment_gap_low if adaptive_head_alignment else None,
                'gap_high': head_alignment_gap_high if adaptive_head_alignment else None,
                'gap_source': 'current_task_train',
                'pre_alignment_train_diagonal': round(
                    float(pre_align_train_strict['accuracy']), 3
                ),
                'pre_alignment_train_masked_diagonal': round(
                    float(pre_align_train_masked['accuracy']), 3
                ),
                'pre_alignment_train_gap': round(float(pre_align_train_gap), 3),
                'lr': round(float(head_alignment_lr_value), 10),
            }
            if effective_steps > 0:
                _replay_only_calibrate_derpp_head(
                    head=head,
                    buffer=buffer,
                    steps=effective_steps,
                    batch_size=batch_size,
                    lr=head_alignment_lr_value,
                    device=device,
                )
            print(
                f'  head-align  mode={log_mode}  '
                f'steps={effective_steps}/{requested_steps}  '
                f'gap_train={pre_align_train_gap:.2f} pp  '
                f'scale={gate_scale:.2f}  lr={head_alignment_lr_value:g}'
            )
        del feats, logits_new, lbls

        strict_now = _evaluate_c100_detailed(
            head,
            model,
            task['test_ds'],
            device,
            batch_size,
            bic_records=bic_records,
        )
        acc_now = strict_now['accuracy']
        plasticity[name] = round(acc_now, 3)
        R[j][j] = round(acc_now, 3)
        task_margin_diagonal[name] = round(float(strict_now['mean_margin']), 5)
        task_positive_margin_rate[name] = round(float(strict_now['positive_margin_rate']), 3)

        masked_now = _evaluate_c100_detailed(
            head, model, task['test_ds'], device, batch_size,
            allowed_class_ids=[int(c) for c in task['class_ids']],
            bic_records=bic_records,
        )
        masked_acc = masked_now['accuracy']
        task_masked_diagonal[name] = round(masked_acc, 3)
        global_diagonal_gap[name] = round(masked_acc - acc_now, 3)

        print(f'  R[{j}][{j}]: {acc_now:.2f}%  masked={masked_acc:.2f}% '
              f'gap={masked_acc-acc_now:.2f} pp  |buf|={len(buffer)}')

        if calibrate_diagonal:
            head_state = _clone_head_state(head)
            try:
                _replay_only_calibrate_derpp_head(
                    head=head,
                    buffer=buffer,
                    steps=calibration_steps,
                    batch_size=batch_size,
                    lr=lr if calibration_lr is None else calibration_lr,
                    device=device,
                )
                cal_now = _evaluate_c100_detailed(
                    head,
                    model,
                    task['test_ds'],
                    device,
                    batch_size,
                )
            finally:
                _restore_head_state(head, head_state)
            cal_acc = cal_now['accuracy']
            calibrated_diagonal[name] = round(cal_acc, 3)
            calibrated_diagonal_gain[name] = round(cal_acc - acc_now, 3)
            calibrated_margin_crossing[name] = _summarize_margin_boundary_crossing(
                strict_now['margins'],
                cal_now['margins'],
            )
            crossing = calibrated_margin_crossing[name]
            print(f'  R_cal[{j}][{j}]: {cal_acc:.2f}%  '
                  f'gain={cal_acc-acc_now:+.2f} pp  '
                  f'net_cross={crossing.get("net_crossing", 0.0):+.2f} pp')

        for i in range(j):
            acc_i   = _evaluate_c100(
                head,
                model,
                all_test_ds[i],
                device,
                batch_size,
                bic_records=bic_records,
            )
            R[i][j] = round(acc_i, 3)
            print(f'  R[{i}][{j}] ({task_names[i]}): {acc_i:.2f}%')

        task_times[name] = round(time.time() - t_task, 1)

    T_done   = len(task_names)
    accuracy = {task_names[i]: round(R[i][T_done-1], 3) for i in range(T_done)}
    avg_acc  = sum(accuracy.values()) / T_done

    bwt_vals = [R[i][T_done-1] - R[i][i]
                for i in range(T_done-1)
                if R[i][T_done-1] is not None and R[i][i] is not None]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    forgetting: Dict[str, float] = {}
    for i in range(T_done-1):
        peak  = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done-1]
        forgetting[task_names[i]] = round(max(0.0, peak - final), 3)
    avg_fm = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0
    mean_gap = sum(global_diagonal_gap.values()) / len(global_diagonal_gap) if global_diagonal_gap else 0.0

    d_value = None
    d_all_tasks = None
    bwt_cal = None
    bwt_cal_per_task = None
    net_crossing = None
    net_crossing_all_tasks = None
    if calibrate_diagonal and calibrated_diagonal:
        d_all_vals = list(calibrated_diagonal_gain.values())
        d_all_tasks = sum(d_all_vals) / len(d_all_vals) if d_all_vals else None
        d_vals = [
            calibrated_diagonal_gain[task_names[i]]
            for i in range(T_done - 1)
            if task_names[i] in calibrated_diagonal_gain
        ]
        d_value = sum(d_vals) / len(d_vals) if d_vals else None
        bwt_cal_per_task = {}
        bwt_cal_vals = []
        for i in range(T_done - 1):
            key = task_names[i]
            if key in calibrated_diagonal and R[i][T_done-1] is not None:
                val = R[i][T_done-1] - calibrated_diagonal[key]
                bwt_cal_per_task[key] = round(val, 3)
                bwt_cal_vals.append(val)
        bwt_cal = sum(bwt_cal_vals) / len(bwt_cal_vals) if bwt_cal_vals else None
        net_vals = [
            calibrated_margin_crossing[task_names[i]].get('net_crossing')
            for i in range(T_done - 1)
            if task_names[i] in calibrated_margin_crossing
            and isinstance(calibrated_margin_crossing[task_names[i]], dict)
            and calibrated_margin_crossing[task_names[i]].get('net_crossing') is not None
        ]
        net_crossing = sum(net_vals) / len(net_vals) if net_vals else None
        net_all_vals = [
            c.get('net_crossing')
            for c in calibrated_margin_crossing.values()
            if isinstance(c, dict) and c.get('net_crossing') is not None
        ]
        net_crossing_all_tasks = (
            sum(net_all_vals) / len(net_all_vals)
            if net_all_vals
            else None
        )

    elapsed = time.time() - t_start
    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  FM={avg_fm:.2f}%')

    return {
        'method':                 method_name,
        'dataset':                dataset_name,
        'run_id':                 run_id,
        'seed':                   seed,
        'n_tasks':                n_tasks,
        'buffer_size':            buffer_size,
        'replay_capacity_effective': replay_capacity,
        'n_epochs':               n_epochs,
        'alpha':                  alpha,
        'beta':                   beta,
        'device':                 device,
        'calibrate_diagonal':     calibrate_diagonal,
        'calibration_steps':      calibration_steps if calibrate_diagonal else 0,
        'calibration_lr':         round(lr if calibration_lr is None else calibration_lr, 10),
        'post_task_head_alignment': post_task_head_alignment,
        'head_alignment_mode':    head_alignment_mode,
        'head_alignment_steps':   head_alignment_steps if post_task_head_alignment else 0,
        'head_alignment_lr':      (
            round(float(head_alignment_lr_value), 10)
            if post_task_head_alignment
            else None
        ),
        'adaptive_head_alignment': adaptive_head_alignment,
        'head_alignment_gap_low': (
            head_alignment_gap_low if adaptive_head_alignment else None
        ),
        'head_alignment_gap_high': (
            head_alignment_gap_high if adaptive_head_alignment else None
        ),
        'head_alignment_gap_source': (
            'current_task_train' if post_task_head_alignment else None
        ),
        'head_alignment':         head_alignment_records,
        'weight_alignment':       weight_alignment,
        'weight_alignment_method': (
            'cvpr2020_mean_weight_norm' if weight_alignment else None
        ),
        'weight_alignment_scope': (
            'new_class_weights_only' if weight_alignment else None
        ),
        'weight_alignment_bias':  ('unchanged' if weight_alignment else None),
        'weight_alignment_records': weight_alignment_records,
        'bias_correction':        bias_correction,
        'bias_correction_method': ('cvpr2019_bic' if bias_correction else None),
        'bic_val_ratio':          bic_val_ratio if bias_correction else None,
        'bic_val_capacity':       bic_val_capacity if bias_correction else 0,
        'bic_epochs':             bic_epochs if bias_correction else 0,
        'bic_lr':                 bic_lr if bias_correction else None,
        'bic_batch_size':         bic_batch_size if bias_correction else None,
        'bic_records':            bic_records,
        'bic_val_buffer_fill':    len(bic_val_buffer),
        'bic_val_class_counts':   bic_val_buffer.class_counts,
        'elapsed_s':              round(elapsed, 1),
        'accuracy':               accuracy,
        'avg_acc':                round(avg_acc, 5),
        'bwt':                    round(bwt, 3),
        'mean_diagonal_gap':      round(mean_gap, 5),
        'D':                      round(d_value, 5) if d_value is not None else None,
        'D_all_tasks':            round(d_all_tasks, 5) if d_all_tasks is not None else None,
        'BWT_cal':                round(bwt_cal, 5) if bwt_cal is not None else None,
        'net_crossing':           round(net_crossing, 5) if net_crossing is not None else None,
        'net_crossing_all_tasks': round(net_crossing_all_tasks, 5) if net_crossing_all_tasks is not None else None,
        'BWT_cal_per_task':       bwt_cal_per_task,
        'calibrated_diagonal':    calibrated_diagonal,
        'calibrated_diagonal_gain': calibrated_diagonal_gain,
        'calibrated_margin_crossing': calibrated_margin_crossing,
        'task_masked_diagonal':   task_masked_diagonal,
        'global_diagonal_gap':    global_diagonal_gap,
        'task_margin_diagonal':   task_margin_diagonal,
        'task_positive_margin_rate': task_positive_margin_rate,
        'forgetting':             forgetting,
        'avg_forgetting':         round(avg_fm, 3),
        'plasticity_per_task':    plasticity,
        'training_time_per_task': task_times,
        'buffer_fill':            len(buffer),
        'task_names':             task_names,
        'task_class_ids':         task_class_ids_seen,
        'task_raw_class_ids':     task_raw_class_ids_seen,
        'task_train_counts':      task_train_counts,
        'task_train_used_counts': task_train_used_counts,
        'task_bic_val_counts':    task_bic_val_counts,
        'task_test_counts':       task_test_counts,
        'R_matrix':               R,
    }
