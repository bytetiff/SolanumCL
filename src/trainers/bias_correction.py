"""BiC bias-correction utilities for trainable linear Class-IL heads."""

from __future__ import annotations

import random
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def resolve_bic_capacities(
    buffer_size: int,
    bias_correction: bool,
    bic_val_ratio: float,
) -> Tuple[int, int]:
    if buffer_size <= 0:
        raise ValueError("buffer_size must be positive")
    if not bias_correction:
        return buffer_size, 0
    if not (0.0 < bic_val_ratio < 1.0):
        raise ValueError("bic_val_ratio must be in (0, 1) when BiC is enabled")
    bic_val_capacity = int(round(float(buffer_size) * float(bic_val_ratio)))
    bic_val_capacity = min(max(1, bic_val_capacity), buffer_size - 1)
    return buffer_size - bic_val_capacity, bic_val_capacity


def apply_bic_logits(
    logits: torch.Tensor,
    new_class_ids: Sequence[int],
    alpha: float | torch.Tensor,
    beta: float | torch.Tensor,
) -> torch.Tensor:
    """Return logits with BiC affine correction applied to selected classes."""

    if logits.ndim != 2:
        raise ValueError("logits must have shape [N, C]")
    class_ids = sorted({int(class_id) for class_id in new_class_ids})
    if not class_ids:
        return logits.clone()
    if min(class_ids) < 0 or max(class_ids) >= logits.shape[1]:
        raise ValueError("new_class_ids must refer to existing logit columns")

    out = logits.clone()
    idx = torch.tensor(class_ids, dtype=torch.long, device=logits.device)
    corrected = out.index_select(1, idx) * alpha + beta
    out.index_copy_(1, idx, corrected)
    return out


def apply_bic_records(
    logits: torch.Tensor,
    records: Optional[Mapping[str, Mapping] | Iterable[Mapping]],
) -> torch.Tensor:
    if not records:
        return logits
    iterable = records.values() if isinstance(records, Mapping) else records
    out = logits
    for record in iterable:
        if not record or not record.get("applied"):
            continue
        out = apply_bic_logits(
            out,
            record.get("new_class_ids", []),
            float(record["alpha"]),
            float(record["beta"]),
        )
    return out


def stratified_holdout_indices(
    labels: torch.Tensor,
    val_ratio: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if labels.ndim != 1:
        raise ValueError("labels must have shape [N]")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0, 1)")
    if labels.numel() == 0 or val_ratio == 0.0:
        all_idx = torch.arange(labels.numel(), dtype=torch.long)
        return all_idx, torch.empty(0, dtype=torch.long)

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    train_parts: List[torch.Tensor] = []
    val_parts: List[torch.Tensor] = []
    for class_id in sorted(int(c) for c in labels.unique().tolist()):
        idx = torch.nonzero(labels == class_id, as_tuple=False).flatten()
        if idx.numel() <= 1:
            train_parts.append(idx)
            continue
        perm = idx[torch.randperm(idx.numel(), generator=generator)]
        n_val = int(round(float(idx.numel()) * float(val_ratio)))
        n_val = min(max(1, n_val), int(idx.numel()) - 1)
        val_parts.append(perm[:n_val])
        train_parts.append(perm[n_val:])

    train_idx = (
        torch.cat(train_parts).sort().values
        if train_parts
        else torch.empty(0, dtype=torch.long)
    )
    val_idx = (
        torch.cat(val_parts).sort().values
        if val_parts
        else torch.empty(0, dtype=torch.long)
    )
    return train_idx, val_idx


def split_feature_holdout(
    feats: torch.Tensor,
    labels: torch.Tensor,
    val_ratio: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if feats.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have matching first dimension")
    train_idx, val_idx = stratified_holdout_indices(labels.cpu(), val_ratio, seed)
    return (
        feats.index_select(0, train_idx),
        labels.index_select(0, train_idx),
        feats.index_select(0, val_idx),
        labels.index_select(0, val_idx),
        train_idx,
        val_idx,
    )


class BiCValidationBuffer:
    """Class-balanced validation memory for BiC alpha/beta fitting."""

    def __init__(self, capacity: int, seed: int = 42):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = int(capacity)
        self._features: List[torch.Tensor] = []
        self._labels: List[int] = []
        self._rng = random.Random(int(seed))

    def add_batch(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        if self.capacity == 0 or feats.numel() == 0:
            return
        if feats.shape[0] != labels.shape[0]:
            raise ValueError("features and labels must have matching first dimension")
        for feat, label in zip(feats.cpu(), labels.cpu().tolist()):
            self._features.append(feat.clone())
            self._labels.append(int(label))
        self._prune()

    def tensors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self._features:
            return torch.empty(0), torch.empty(0, dtype=torch.long)
        return torch.stack(self._features), torch.tensor(self._labels, dtype=torch.long)

    @property
    def class_counts(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for label in self._labels:
            counts[label] = counts.get(label, 0) + 1
        return dict(sorted(counts.items()))

    def __len__(self) -> int:
        return len(self._features)

    def _prune(self) -> None:
        if len(self._features) <= self.capacity:
            return
        class_ids = sorted(set(self._labels))
        if not class_ids:
            return
        base = self.capacity // len(class_ids)
        remainder = self.capacity % len(class_ids)
        quotas = {
            class_id: base + (1 if rank < remainder else 0)
            for rank, class_id in enumerate(class_ids)
        }
        keep: List[int] = []
        for class_id in class_ids:
            idxs = [i for i, label in enumerate(self._labels) if label == class_id]
            quota = quotas[class_id]
            if len(idxs) <= quota:
                keep.extend(idxs)
                continue
            shuffled = list(idxs)
            self._rng.shuffle(shuffled)
            keep.extend(shuffled[:quota])
        keep = sorted(keep)
        self._features = [self._features[i] for i in keep]
        self._labels = [self._labels[i] for i in keep]


def _collect_head_logits(
    head: nn.Module,
    features: torch.Tensor,
    device: str,
    batch_size: int,
) -> torch.Tensor:
    try:
        original_device = next(head.parameters()).device
    except StopIteration:
        original_device = torch.device("cpu")
    head.eval()
    head.to(device)
    out: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            batch = features[start : start + batch_size].to(device)
            out.append(head(batch).detach().cpu())
    head.to(original_device)
    return torch.cat(out, dim=0) if out else torch.empty(0)


def _scoped_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_ids: Sequence[int],
) -> float:
    if logits.numel() == 0 or labels.numel() == 0:
        return 0.0
    scope = torch.tensor(sorted({int(c) for c in class_ids}), dtype=torch.long)
    if scope.numel() == 0:
        return 0.0
    scoped_logits = logits.index_select(1, scope)
    preds = scope[scoped_logits.argmax(dim=1)]
    return 100.0 * (preds == labels.cpu()).float().mean().item()


def train_bic_correction(
    head: nn.Module,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    seen_class_ids: Sequence[int],
    new_class_ids: Sequence[int],
    epochs: int,
    lr: float,
    batch_size: int,
    device: str,
    existing_records: Optional[Mapping[str, Mapping] | Iterable[Mapping]] = None,
) -> dict:
    seen_ids = sorted({int(c) for c in seen_class_ids})
    new_ids = sorted({int(c) for c in new_class_ids})
    old_ids = [class_id for class_id in seen_ids if class_id not in set(new_ids)]
    if not old_ids:
        return {
            "applied": False,
            "reason": "no_old_classes",
            "old_class_ids": old_ids,
            "new_class_ids": new_ids,
            "n_val": int(val_labels.numel()),
        }
    if epochs <= 0:
        return {
            "applied": False,
            "reason": "non_positive_epochs",
            "old_class_ids": old_ids,
            "new_class_ids": new_ids,
            "n_val": int(val_labels.numel()),
        }

    if val_labels.numel() == 0:
        return {
            "applied": False,
            "reason": "empty_validation_buffer",
            "old_class_ids": old_ids,
            "new_class_ids": new_ids,
            "n_val": 0,
        }

    seen_set = set(seen_ids)
    keep = torch.tensor(
        [int(label) in seen_set for label in val_labels.cpu().tolist()],
        dtype=torch.bool,
    )
    if not bool(keep.any().item()):
        return {
            "applied": False,
            "reason": "no_seen_validation_samples",
            "old_class_ids": old_ids,
            "new_class_ids": new_ids,
            "n_val": 0,
        }
    feats = val_features.index_select(0, torch.nonzero(keep, as_tuple=False).flatten())
    labels = val_labels.index_select(0, torch.nonzero(keep, as_tuple=False).flatten())

    base_logits = _collect_head_logits(head, feats, device, max(1, batch_size))
    base_logits = apply_bic_records(base_logits, existing_records)
    val_acc_before = _scoped_accuracy(base_logits, labels, seen_ids)

    alpha = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32, device=device))
    beta = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([alpha, beta], lr=lr)

    logits_ds = base_logits.to(device)
    labels_ds = labels.to(device)
    scope = torch.tensor(seen_ids, dtype=torch.long, device=device)
    label_map = torch.full(
        (max(seen_ids) + 1,),
        -1,
        dtype=torch.long,
        device=device,
    )
    for pos, class_id in enumerate(seen_ids):
        label_map[class_id] = pos

    loader = DataLoader(
        TensorDataset(logits_ds, labels_ds),
        batch_size=max(1, int(batch_size)),
        shuffle=True,
    )
    for _ in range(int(epochs)):
        for logits_b, labels_b in loader:
            optimizer.zero_grad(set_to_none=True)
            corrected = apply_bic_logits(logits_b, new_ids, alpha, beta)
            scoped = corrected.index_select(1, scope)
            local_labels = label_map.index_select(0, labels_b)
            loss = F.cross_entropy(scoped, local_labels)
            loss.backward()
            optimizer.step()

    with torch.no_grad():
        after_logits = apply_bic_logits(
            base_logits,
            new_ids,
            float(alpha.detach().cpu().item()),
            float(beta.detach().cpu().item()),
        )
    val_acc_after = _scoped_accuracy(after_logits, labels, seen_ids)
    return {
        "applied": True,
        "method": "cvpr2019_bic",
        "old_class_ids": old_ids,
        "new_class_ids": new_ids,
        "n_val": int(labels.numel()),
        "alpha": round(float(alpha.detach().cpu().item()), 8),
        "beta": round(float(beta.detach().cpu().item()), 8),
        "val_acc_before": round(float(val_acc_before), 3),
        "val_acc_after": round(float(val_acc_after), 3),
    }
