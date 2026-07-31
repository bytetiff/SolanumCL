
from __future__ import annotations

import math
import random as _rnd
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import TomatoConvNeXt

from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_ROOT, CKPT_S1, LEAFNET_TASKS,
    DTYPE, TEST_TF,
    _FlatDataset, _scan_leafnet_prefix, _assign_labels, _stratified_split,
)
from src.trainers.sgfr_cifar100_trainer import _summarize_margin_boundary_crossing
from src.trainers.fecam_leafnet_trainer import (
    _load_backbone, _extract_features,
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

TOMATO_PREFIX    = ['Tomato__']
N_STAGE1_CLASSES = 11
FEAT_DIM         = 768


def make_derpp_leafnet_protocol(
    *,
    buffer_size: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
    alpha: float,
    beta: float,
    device: str,
    imagenet_only: bool = True,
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
        'adaptive_gap_train'
        if adaptive_head_alignment
        else ('fixed' if post_task_head_alignment else 'none')
    )
    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_classes = sorted({cls for _, cls in tomato_raw})
    task_class_names = [tomato_classes]
    task_prefixes = [TOMATO_PREFIX]
    for _task_name, prefixes in LEAFNET_TASKS:
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_class_names.append(sorted({cls for _, cls in raw}))
        task_prefixes.append(list(prefixes))

    task_names = ['Tomato'] + [name for name, _prefixes in LEAFNET_TASKS]
    return {
        'method': 'derpp_leafnet',
        'dataset': 'leafnet',
        'dataset_root': str(LEAFNET_ROOT),
        'task_order': 'tomato_then_leafnet_tasks',
        'n_tasks': len(task_names),
        'task_names': task_names,
        'task_prefixes': task_prefixes,
        'task_class_names': task_class_names,
        'class_count_total': sum(len(names) for names in task_class_names),
        'label_mode': 'dense_incremental_by_task_order',
        'backbone': 'convnext_tiny',
        'pretraining': 'imagenet1k' if imagenet_only else 'tomato_stage1',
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
        'imagenet_only': imagenet_only,
        'calibrate_diagonal': calibrate_diagonal,
        'calibration_steps': calibration_steps if calibrate_diagonal else 0,
        'calibration_lr': lr if calibration_lr is None else calibration_lr,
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
            'cvpr2020_mean_weight_norm' if weight_alignment else None
        ),
        'weight_alignment_scope': (
            'new_class_weights_only' if weight_alignment else None
        ),
        'weight_alignment_bias': (
            'unchanged' if weight_alignment else None
        ),
        'bias_correction': bias_correction,
        'bias_correction_method': 'cvpr2019_bic' if bias_correction else None,
        'bic_val_ratio': bic_val_ratio if bias_correction else None,
        'bic_val_capacity': bic_val_capacity if bias_correction else 0,
        'bic_epochs': bic_epochs if bias_correction else 0,
        'bic_lr': bic_lr if bias_correction else None,
        'bic_batch_size': bic_batch_size if bias_correction else None,
    }


# Reservoir buffer

class FeatureReservoirBuffer:

    def __init__(self, capacity: int):
        self.capacity  = capacity
        self._features: List[torch.Tensor] = []
        self._labels:   List[int]          = []
        self._logits:   List[torch.Tensor] = []
        self._n_seen:   int                = 0

    def add_batch(
        self,
        feats:  torch.Tensor,   # [N, D]
        labels: torch.Tensor,   # [N]
        logits: torch.Tensor,   # [N, C]
    ) -> None:
        for f, lbl, g in zip(feats.cpu(), labels.cpu().tolist(), logits.detach().cpu()):
            self._n_seen += 1
            if len(self._features) < self.capacity:
                self._features.append(f)
                self._labels.append(int(lbl))
                self._logits.append(g)
            else:
                idx = _rnd.randint(0, self._n_seen - 1)
                if idx < self.capacity:
                    self._features[idx] = f
                    self._labels[idx]   = int(lbl)
                    self._logits[idx]   = g

    def sample(self, n: int) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Returns (feats [B,D], labels [B], list of logit tensors)."""
        size    = len(self._features)
        indices = _rnd.sample(range(size), min(n, size))
        feats   = torch.stack([self._features[i] for i in indices])
        labels  = torch.tensor([self._labels[i]  for i in indices], dtype=torch.long)
        logits  = [self._logits[i]                for i in indices]
        return feats, labels, logits

    def __len__(self) -> int:
        return len(self._features)

    @property
    def class_ids(self) -> List[int]:
        return sorted(set(self._labels))


# Linear head (grows as new classes arrive)

class _GrowingHead(nn.Module):

    def __init__(self, feat_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(feat_dim, n_classes)
        nn.init.xavier_uniform_(self.fc.weight, gain=0.1)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)

    def expand(self, n_new: int) -> None:
        old_n  = self.fc.out_features
        new_fc = nn.Linear(self.fc.in_features, old_n + n_new)
        with torch.no_grad():
            new_fc.weight[:old_n] = self.fc.weight
            new_fc.bias[:old_n]   = self.fc.bias
            nn.init.xavier_uniform_(new_fc.weight[old_n:], gain=0.1)
            nn.init.zeros_(new_fc.bias[old_n:])
        self.fc = new_fc

    @property
    def n_classes(self) -> int:
        return self.fc.out_features


# Loss helpers

def _der_mse_loss(
    current_logits: torch.Tensor,           # [B, C_current]
    stored_logits:  List[torch.Tensor],     # list of [C_stored_i] (variable)
) -> torch.Tensor:
    """MSE on stored logit dimensions only (handles variable-length logits)."""
    device = current_logits.device
    acc    = torch.tensor(0.0, device=device, requires_grad=False)
    for i, stored in enumerate(stored_logits):
        n   = stored.shape[0]
        acc = acc + F.mse_loss(current_logits[i, :n], stored.to(device))
    return acc / len(stored_logits)


def _masked_ce(
    logits:    torch.Tensor,   # [B, C]
    labels:    torch.Tensor,
    class_ids: List[int],
) -> torch.Tensor:
    """CE restricted to class_ids columns; labels are global ids."""
    idx       = torch.tensor(class_ids, dtype=torch.long, device=logits.device)
    sub       = logits[:, idx]
    id2local  = {c: i for i, c in enumerate(class_ids)}
    local_lbl = torch.tensor([id2local[l.item()] for l in labels], device=logits.device)
    return F.cross_entropy(sub, local_lbl)


# Per-task training

def _train_task(
    head:       _GrowingHead,
    buffer:     FeatureReservoirBuffer,
    feats:      torch.Tensor,   # [N, D]  new task features (CPU)
    labels:     torch.Tensor,   # [N]     new task labels (CPU)
    new_class_ids: List[int],
    n_epochs:   int,
    batch_size: int,
    lr:         float,
    alpha:      float,           # MSE weight
    beta:       float,           # CE replay weight
    device:     str,
) -> None:
    head.to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)

    ds     = TensorDataset(feats, labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    buf_sample_n = batch_size

    for epoch in range(n_epochs):
        head.train()
        for f_batch, l_batch in loader:
            f_batch = f_batch.to(device)
            l_batch = l_batch.to(device)

            logits_new = head(f_batch)
            # CE only over new class columns (avoid old logit suppression via full softmax)
            loss = _masked_ce(logits_new, l_batch, new_class_ids)

            if len(buffer) > 0:
                buf_feats, buf_labels, buf_stored = buffer.sample(buf_sample_n)
                buf_feats  = buf_feats.to(device)
                buf_labels = buf_labels.to(device)

                logits_buf = head(buf_feats)

                # dark experience: MSE on stored logit dimensions
                if alpha > 0:
                    loss = loss + alpha * _der_mse_loss(logits_buf, buf_stored)

                # behavior replay: CE on old class labels
                if beta > 0:
                    old_ids = buffer.class_ids
                    loss = loss + beta * _masked_ce(logits_buf, buf_labels, old_ids)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    head.eval()
    head.to('cpu')


# Evaluation

@torch.no_grad()
def _evaluate(
    head:       _GrowingHead,
    model:      TomatoConvNeXt,
    samples:    List[Tuple[str, int]],
    device:     str,
    batch_size: int = 64,
    bic_records: Optional[Mapping[str, Mapping]] = None,
) -> float:
    if not samples:
        return 0.0
    feats, labels = _extract_features(model, samples, device, batch_size)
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
def _evaluate_detailed(
    head:       _GrowingHead,
    model:      TomatoConvNeXt,
    samples:    List[Tuple[str, int]],
    device:     str,
    batch_size: int = 64,
    allowed_class_ids: Optional[List[int]] = None,
    bic_records: Optional[Mapping[str, Mapping]] = None,
) -> dict:
    if not samples:
        return {
            'accuracy': 0.0,
            'mean_margin': 0.0,
            'positive_margin_rate': 0.0,
            'margins': [],
        }
    feats, labels = _extract_features(model, samples, device, batch_size)
    head.eval()
    head.to(device)
    preds_list = []
    margins: List[float] = []
    if allowed_class_ids is not None:
        valid_allowed = [
            int(class_id)
            for class_id in allowed_class_ids
            if 0 <= int(class_id) < head.n_classes
        ]
        allowed = torch.tensor(valid_allowed, dtype=torch.long, device=device)
        allowed_set = set(valid_allowed)
    else:
        allowed = None
        allowed_set = None

    for i in range(0, feats.shape[0], 256):
        feats_b = feats[i:i+256].to(device)
        labels_b = labels[i:i+256].to(device)
        logits = head(feats_b).float()
        logits = apply_bic_records(logits, bic_records)
        if allowed is not None and allowed.numel() > 0:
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
    pos_rate = (
        100.0 * sum(1 for m in finite_margins if m > 0.0) / len(finite_margins)
        if finite_margins
        else 0.0
    )
    return {
        'accuracy': acc,
        'mean_margin': mean_margin,
        'positive_margin_rate': pos_rate,
        'margins': margins,
    }


def _clone_head_state(head: _GrowingHead) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}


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
        feats, labels, _stored_logits = buffer.sample(batch_size)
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

def run_derpp_leafnet(
    run_id:        int   = 1,
    seed:          int   = 42,
    buffer_size:   int   = 5000,
    n_epochs:      int   = 30,
    batch_size:    int   = 64,
    lr:            float = 3e-4,
    alpha:         float = 0.5,
    beta:          float = 0.5,
    device:        str   = 'xpu',
    imagenet_only: bool  = True,
    save_dir:      Optional[Path] = None,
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

    if save_dir:
        save_dir = Path(save_dir) / f'run_{run_id:02d}'
        save_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    le      = IncrementalLabelEncoder(normalize=False)

    tomato_raw  = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_cls  = sorted({c for _, c in tomato_raw})
    le.fit_new(tomato_cls)
    tomato_data = _assign_labels(tomato_raw, le)
    tomato_train, _, tomato_test = _stratified_split(tomato_data, seed=seed)

    model  = _load_backbone(device, imagenet_only=imagenet_only)
    buffer = FeatureReservoirBuffer(capacity=replay_capacity)
    bic_val_buffer = BiCValidationBuffer(capacity=bic_val_capacity, seed=seed)

    n_tomato = len(tomato_cls)
    head     = _GrowingHead(feat_dim=FEAT_DIM, n_classes=n_tomato)

    all_task_names: List[str] = ['Tomato']
    all_test_data:  Dict[int, List] = {0: tomato_test}

    T = 1 + len(LEAFNET_TASKS)
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    task_class_ids_seen: List[List[int]] = [list(le.task_class_ids[0])]
    task_train_counts: List[int] = [len(tomato_train)]
    task_train_used_counts: List[int] = []
    task_bic_val_counts: List[int] = []
    task_test_counts: List[int] = [len(tomato_test)]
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

    print(f'\n[Run {run_id}] Task 1/{T}: Tomato  (n_classes={n_tomato})')
    tom_feats, tom_labels = _extract_features(model, tomato_train, device, batch_size)
    if bias_correction:
        tom_feats, tom_labels, bic_feats, bic_lbls, _train_idx, _val_idx = split_feature_holdout(
            tom_feats,
            tom_labels,
            bic_val_ratio,
            seed,
        )
        bic_val_buffer.add_batch(bic_feats, bic_lbls)
        task_bic_val_counts.append(int(bic_lbls.numel()))
        print(
            f'  bic-holdout  train={tom_labels.numel()}  '
            f'val_add={bic_lbls.numel()}  val_buf={len(bic_val_buffer)}/'
            f'{bic_val_capacity}'
        )
    else:
        task_bic_val_counts.append(0)
    task_train_used_counts.append(int(tom_labels.numel()))

    _train_task(
        head, buffer, tom_feats, tom_labels,
        new_class_ids=le.task_class_ids[0],
        n_epochs=n_epochs, batch_size=batch_size,
        lr=lr, alpha=alpha, beta=beta, device=device,
    )

    if weight_alignment:
        wa_record = apply_weight_alignment(
            head,
            [],
            le.task_class_ids[0],
        )
        weight_alignment_records['Tomato'] = wa_record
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
        bic_record = train_bic_correction(
            head=head,
            val_features=val_feats,
            val_labels=val_lbls,
            seen_class_ids=list(le.task_class_ids[0]),
            new_class_ids=list(le.task_class_ids[0]),
            epochs=bic_epochs,
            lr=bic_lr,
            batch_size=bic_batch_size,
            device=device,
            existing_records=bic_records,
        )
        bic_records['Tomato'] = bic_record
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
        tom_feats,
        tom_labels,
        device,
        batch_size=256,
    )
    pre_align_train_masked = _evaluate_head_features_detailed(
        head,
        tom_feats,
        tom_labels,
        device,
        batch_size=256,
        allowed_class_ids=list(le.task_class_ids[0]),
    )
    pre_align_train_gap = (
        pre_align_train_masked['accuracy'] - pre_align_train_strict['accuracy']
    )

    # Fill buffer AFTER training (correct CIL protocol)
    head.eval(); head.to(device)
    with torch.no_grad():
        logits_tom = head(tom_feats.to(device)).cpu()
    head.to('cpu')
    buffer.add_batch(tom_feats, tom_labels, logits_tom)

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
        head_alignment_records['Tomato'] = {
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
    del tom_feats, logits_tom

    strict_now = _evaluate_detailed(
        head,
        model,
        tomato_test,
        device,
        batch_size,
        bic_records=bic_records,
    )
    r00 = strict_now['accuracy']
    R[0][0] = round(r00, 3)
    plasticity: Dict[str, float] = {'Tomato': round(r00, 3)}
    task_margin_diagonal['Tomato'] = round(float(strict_now['mean_margin']), 5)
    task_positive_margin_rate['Tomato'] = round(float(strict_now['positive_margin_rate']), 3)

    masked_now = _evaluate_detailed(
        head, model, tomato_test, device, batch_size,
        allowed_class_ids=list(le.task_class_ids[0]),
        bic_records=bic_records,
    )
    masked_acc = masked_now['accuracy']
    task_masked_diagonal['Tomato'] = round(masked_acc, 3)
    global_diagonal_gap['Tomato'] = round(masked_acc - r00, 3)
    print(f'  R[0][0] (Tomato): {r00:.2f}%  masked={masked_acc:.2f}% '
          f'gap={masked_acc-r00:.2f} pp  |buf|={len(buffer)}')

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
            cal_now = _evaluate_detailed(
                head,
                model,
                tomato_test,
                device,
                batch_size,
            )
        finally:
            _restore_head_state(head, head_state)
        cal_acc = cal_now['accuracy']
        calibrated_diagonal['Tomato'] = round(cal_acc, 3)
        calibrated_diagonal_gain['Tomato'] = round(cal_acc - r00, 3)
        calibrated_margin_crossing['Tomato'] = _summarize_margin_boundary_crossing(
            strict_now['margins'],
            cal_now['margins'],
        )
        crossing = calibrated_margin_crossing['Tomato']
        print(f'  R_cal[0][0] (Tomato): {cal_acc:.2f}%  '
              f'gain={cal_acc-r00:+.2f} pp  '
              f'net_cross={crossing.get("net_crossing", 0.0):+.2f} pp')

    task_times: Dict[str, float] = {}

    for task_idx, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        t_task = time.time()
        j      = task_idx + 1

        raw      = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_cls = sorted({c for _, c in raw})
        le.fit_new(task_cls)
        labeled  = _assign_labels(raw, le)
        tr, _, te = _stratified_split(labeled, seed=seed)

        all_task_names.append(task_name)
        all_test_data[j] = te
        task_class_ids_seen.append([int(c) for c in le.task_class_ids[j]])
        task_train_counts.append(len(tr))
        task_test_counts.append(len(te))

        n_new = len(task_cls)
        head.expand(n_new)

        print(f'\n[Run {run_id}] Task {j+1}/{T}: {task_name}  '
              f'(train={len(tr)}, test={len(te)}, n_new={n_new}, head={head.n_classes})')

        feats, lbls = _extract_features(model, tr, device, batch_size)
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
            head, buffer, feats, lbls,
            new_class_ids=le.task_class_ids[j],
            n_epochs=n_epochs, batch_size=batch_size,
            lr=lr, alpha=alpha, beta=beta, device=device,
        )

        if weight_alignment:
            old_class_ids = [
                int(class_id)
                for previous_task in task_class_ids_seen[:-1]
                for class_id in previous_task
            ]
            new_class_ids = [int(c) for c in le.task_class_ids[j]]
            wa_record = apply_weight_alignment(
                head,
                old_class_ids,
                new_class_ids,
            )
            weight_alignment_records[task_name] = wa_record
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
            new_class_ids = [int(c) for c in le.task_class_ids[j]]
            bic_record = train_bic_correction(
                head=head,
                val_features=val_feats,
                val_labels=val_lbls,
                seen_class_ids=seen_class_ids,
                new_class_ids=new_class_ids,
                epochs=bic_epochs,
                lr=bic_lr,
                batch_size=bic_batch_size,
                device=device,
                existing_records=bic_records,
            )
            bic_records[task_name] = bic_record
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
            allowed_class_ids=[int(c) for c in le.task_class_ids[j]],
        )
        pre_align_train_gap = (
            pre_align_train_masked['accuracy'] - pre_align_train_strict['accuracy']
        )

        # Add to buffer AFTER training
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
            head_alignment_records[task_name] = {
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

        strict_now = _evaluate_detailed(
            head,
            model,
            te,
            device,
            batch_size,
            bic_records=bic_records,
        )
        acc_now = strict_now['accuracy']
        plasticity[task_name] = round(acc_now, 3)
        R[j][j] = round(acc_now, 3)
        task_margin_diagonal[task_name] = round(float(strict_now['mean_margin']), 5)
        task_positive_margin_rate[task_name] = round(float(strict_now['positive_margin_rate']), 3)

        masked_now = _evaluate_detailed(
            head, model, te, device, batch_size,
            allowed_class_ids=[int(c) for c in le.task_class_ids[j]],
            bic_records=bic_records,
        )
        masked_acc = masked_now['accuracy']
        task_masked_diagonal[task_name] = round(masked_acc, 3)
        global_diagonal_gap[task_name] = round(masked_acc - acc_now, 3)

        print(f'  R[{j}][{j}] ({task_name}): {acc_now:.2f}%  '
              f'masked={masked_acc:.2f}%  gap={masked_acc-acc_now:.2f} pp  '
              f'|buf|={len(buffer)}')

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
                cal_now = _evaluate_detailed(
                    head,
                    model,
                    te,
                    device,
                    batch_size,
                )
            finally:
                _restore_head_state(head, head_state)
            cal_acc = cal_now['accuracy']
            calibrated_diagonal[task_name] = round(cal_acc, 3)
            calibrated_diagonal_gain[task_name] = round(cal_acc - acc_now, 3)
            calibrated_margin_crossing[task_name] = _summarize_margin_boundary_crossing(
                strict_now['margins'],
                cal_now['margins'],
            )
            crossing = calibrated_margin_crossing[task_name]
            print(f'  R_cal[{j}][{j}] ({task_name}): {cal_acc:.2f}%  '
                  f'gain={cal_acc-acc_now:+.2f} pp  '
                  f'net_cross={crossing.get("net_crossing", 0.0):+.2f} pp')

        for i in range(j):
            t_name = all_task_names[i]
            acc_i  = _evaluate(
                head,
                model,
                all_test_data[i],
                device,
                batch_size,
                bic_records=bic_records,
            )
            R[i][j] = round(acc_i, 3)
            print(f'  R[{i}][{j}] ({t_name}): {acc_i:.2f}%')

        task_times[task_name] = round(time.time() - t_task, 1)

    T_done   = len(all_task_names)
    accuracy = {
        name: round(R[i][T_done - 1], 3)
        for i, name in enumerate(all_task_names)
    }
    avg_acc = sum(accuracy.values()) / len(accuracy)

    bwt_vals = [
        R[i][T_done - 1] - R[i][i]
        for i in range(T_done - 1)
        if R[i][T_done - 1] is not None and R[i][i] is not None
    ]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    forgetting: Dict[str, float] = {}
    for i in range(T_done - 1):
        name  = all_task_names[i]
        peak  = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done - 1]
        forgetting[name] = round(max(0.0, peak - final), 3)
    avg_forgetting = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0
    mean_gap = (
        sum(global_diagonal_gap.values()) / len(global_diagonal_gap)
        if global_diagonal_gap
        else 0.0
    )

    d_value = None
    bwt_cal = None
    bwt_cal_per_task = None
    net_crossing = None
    if calibrate_diagonal and calibrated_diagonal:
        d_vals = list(calibrated_diagonal_gain.values())
        d_value = sum(d_vals) / len(d_vals)
        bwt_cal_per_task = {}
        bwt_cal_vals = []
        for i in range(T_done - 1):
            key = all_task_names[i]
            if key in calibrated_diagonal and R[i][T_done - 1] is not None:
                val = R[i][T_done - 1] - calibrated_diagonal[key]
                bwt_cal_per_task[key] = round(val, 3)
                bwt_cal_vals.append(val)
        bwt_cal = sum(bwt_cal_vals) / len(bwt_cal_vals) if bwt_cal_vals else None
        net_vals = [
            crossing.get('net_crossing')
            for crossing in calibrated_margin_crossing.values()
            if isinstance(crossing, dict) and crossing.get('net_crossing') is not None
        ]
        net_crossing = sum(net_vals) / len(net_vals) if net_vals else None

    elapsed = time.time() - t_start
    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  FM={avg_forgetting:.2f}%')
    if calibrate_diagonal:
        print(f'  Gap={mean_gap:.2f} pp  D={d_value if d_value is not None else 0.0:+.2f} pp  '
              f'BWT_cal={bwt_cal if bwt_cal is not None else 0.0:+.2f} pp')
    print(f'  Buffer: {len(buffer)}/{replay_capacity} samples')

    return {
        'method':              'derpp_leafnet',
        'run_id':              run_id,
        'seed':                seed,
        'imagenet_only':       imagenet_only,
        'buffer_size':         buffer_size,
        'replay_capacity_effective': replay_capacity,
        'n_epochs':            n_epochs,
        'lr':                  lr,
        'alpha':               alpha,
        'beta':                beta,
        'device':              device,
        'calibrate_diagonal':  calibrate_diagonal,
        'calibration_steps':   calibration_steps if calibrate_diagonal else 0,
        'calibration_lr':      round(lr if calibration_lr is None else calibration_lr, 10),
        'post_task_head_alignment': post_task_head_alignment,
        'head_alignment_mode': head_alignment_mode,
        'head_alignment_steps': head_alignment_steps if post_task_head_alignment else 0,
        'head_alignment_lr': (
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
        'head_alignment':      head_alignment_records,
        'weight_alignment':    weight_alignment,
        'weight_alignment_method': (
            'cvpr2020_mean_weight_norm' if weight_alignment else None
        ),
        'weight_alignment_scope': (
            'new_class_weights_only' if weight_alignment else None
        ),
        'weight_alignment_bias': ('unchanged' if weight_alignment else None),
        'weight_alignment_records': weight_alignment_records,
        'bias_correction':     bias_correction,
        'bias_correction_method': ('cvpr2019_bic' if bias_correction else None),
        'bic_val_ratio':       bic_val_ratio if bias_correction else None,
        'bic_val_capacity':    bic_val_capacity if bias_correction else 0,
        'bic_epochs':          bic_epochs if bias_correction else 0,
        'bic_lr':              bic_lr if bias_correction else None,
        'bic_batch_size':      bic_batch_size if bias_correction else None,
        'bic_records':         bic_records,
        'bic_val_buffer_fill': len(bic_val_buffer),
        'bic_val_class_counts': bic_val_buffer.class_counts,
        'elapsed_s':           round(elapsed, 1),
        'accuracy':            accuracy,
        'avg_acc':             round(avg_acc, 5),
        'bwt':                 round(bwt, 3),
        'mean_diagonal_gap':   round(mean_gap, 5),
        'D':                   round(d_value, 5) if d_value is not None else None,
        'BWT_cal':             round(bwt_cal, 5) if bwt_cal is not None else None,
        'net_crossing':        round(net_crossing, 5) if net_crossing is not None else None,
        'BWT_cal_per_task':    bwt_cal_per_task,
        'calibrated_diagonal': calibrated_diagonal,
        'calibrated_diagonal_gain': calibrated_diagonal_gain,
        'calibrated_margin_crossing': calibrated_margin_crossing,
        'task_masked_diagonal': task_masked_diagonal,
        'global_diagonal_gap': global_diagonal_gap,
        'task_margin_diagonal': task_margin_diagonal,
        'task_positive_margin_rate': task_positive_margin_rate,
        'forgetting':          forgetting,
        'avg_forgetting':      round(avg_forgetting, 3),
        'plasticity_per_task': plasticity,
        'training_time_per_task': task_times,
        'buffer_fill':         len(buffer),
        'task_names':          all_task_names,
        'task_class_ids':      task_class_ids_seen,
        'task_train_counts':   task_train_counts,
        'task_train_used_counts': task_train_used_counts,
        'task_bic_val_counts': task_bic_val_counts,
        'task_test_counts':    task_test_counts,
        'R_matrix':            R,
    }
