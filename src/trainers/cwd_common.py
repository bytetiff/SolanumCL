from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class CwDFeatureBuffer:
    """Class-balanced feature replay buffer with stored teacher logits.

    This is the feature-protocol adaptation of CwD: we do not perform
    data-free image inversion, but we keep the two transferable ingredients:
    replay consistency and classifier weight debiasing.
    """

    def __init__(self, capacity: int, *, seed: int = 0):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._rng = random.Random(seed)
        self._features: List[torch.Tensor] = []
        self._labels: List[int] = []
        self._teacher_logits: List[torch.Tensor] = []
        self._order: List[int] = []
        self._n_seen = 0
        self._class_means: Dict[int, torch.Tensor] = {}
        self._class_seen_counts: Dict[int, int] = {}

    def __len__(self) -> int:
        return len(self._features)

    @property
    def class_ids(self) -> List[int]:
        return sorted(set(self._labels))

    @property
    def class_counts(self) -> Dict[int, int]:
        return {class_id: self._labels.count(class_id) for class_id in self.class_ids}

    def add_batch(
        self,
        feats: torch.Tensor,
        labels: torch.Tensor,
        teacher_logits: Optional[torch.Tensor] = None,
    ) -> None:
        if teacher_logits is not None and teacher_logits.shape[0] != labels.numel():
            raise ValueError("teacher_logits first dimension must match labels length")

        if teacher_logits is None:
            teacher_rows = [torch.empty(0)] * int(labels.numel())
        else:
            teacher_rows = [row.detach().cpu().float().clone() for row in teacher_logits]

        for feat, label, logits_row in zip(feats.cpu(), labels.cpu().tolist(), teacher_rows):
            class_id = int(label)
            feat = feat.detach().cpu().float().clone()
            self._update_running_mean(class_id, feat)
            self._features.append(feat)
            self._labels.append(class_id)
            self._teacher_logits.append(logits_row)
            self._order.append(self._n_seen)
            self._n_seen += 1
        self._rebalance()

    def sample(
        self,
        n: int,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        if n <= 0 or len(self) == 0:
            return None
        target = min(int(n), len(self))
        selected = self._rng.sample(range(len(self._features)), target)

        feats = torch.stack([self._features[i] for i in selected])
        labels = torch.tensor([self._labels[i] for i in selected], dtype=torch.long)
        max_dim = max((int(self._teacher_logits[i].numel()) for i in selected), default=0)
        teachers = torch.zeros((len(selected), max_dim), dtype=torch.float32)
        mask = torch.zeros((len(selected), max_dim), dtype=torch.bool)
        for row_idx, buf_idx in enumerate(selected):
            row = self._teacher_logits[buf_idx]
            if row.numel() == 0:
                continue
            teachers[row_idx, : row.numel()] = row
            mask[row_idx, : row.numel()] = True
        return feats, labels, teachers, mask

    def _update_running_mean(self, class_id: int, feat: torch.Tensor) -> None:
        count = self._class_seen_counts.get(class_id, 0)
        if count == 0:
            self._class_means[class_id] = feat.clone()
        else:
            mean = self._class_means[class_id]
            self._class_means[class_id] = mean + (feat - mean) / float(count + 1)
        self._class_seen_counts[class_id] = count + 1

    def _rebalance(self) -> None:
        if len(self._features) <= self.capacity:
            return

        classes = self.class_ids
        base = self.capacity // len(classes)
        remainder = self.capacity % len(classes)
        quotas = {
            class_id: base + (1 if idx < remainder else 0)
            for idx, class_id in enumerate(classes)
        }

        keep: set[int] = set()
        for class_id in classes:
            indices = [i for i, label in enumerate(self._labels) if label == class_id]
            mean = self._class_means[class_id]
            ranked = sorted(
                indices,
                key=lambda i: (
                    float(torch.norm(self._features[i] - mean).item()),
                    self._order[i],
                ),
            )
            keep.update(ranked[: quotas[class_id]])

        ordered_keep = [i for i in range(len(self._features)) if i in keep]
        self._features = [self._features[i] for i in ordered_keep]
        self._labels = [self._labels[i] for i in ordered_keep]
        self._teacher_logits = [self._teacher_logits[i] for i in ordered_keep]
        self._order = [self._order[i] for i in ordered_keep]


def _scoped_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: Sequence[int],
) -> torch.Tensor:
    if not seen_class_ids:
        raise ValueError("seen_class_ids must not be empty")
    device = logits.device
    class_ids = [int(class_id) for class_id in seen_class_ids]
    class_idx = torch.tensor(class_ids, dtype=torch.long, device=device)
    scoped_logits = logits.index_select(1, class_idx)
    id_to_local = {class_id: idx for idx, class_id in enumerate(class_ids)}
    local_labels = torch.tensor(
        [id_to_local[int(label.item())] for label in labels],
        dtype=torch.long,
        device=device,
    )
    return F.cross_entropy(scoped_logits, local_labels)


def cwd_consistency_loss(
    logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_mask: torch.Tensor,
    *,
    temperature: float = 2.0,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if teacher_logits.numel() == 0 or teacher_mask.numel() == 0:
        return logits.sum() * 0.0

    valid_rows_cpu = teacher_mask.any(dim=1)
    if not bool(valid_rows_cpu.any()):
        return logits.sum() * 0.0

    width = teacher_logits.shape[1]
    valid_rows = valid_rows_cpu.to(logits.device)
    student = logits[valid_rows, :width] / float(temperature)
    teacher = teacher_logits[valid_rows_cpu].to(logits.device) / float(temperature)
    mask = teacher_mask[valid_rows_cpu].to(logits.device)
    student = student.masked_fill(~mask, -1e9)
    teacher = teacher.masked_fill(~mask, -1e9)
    return F.kl_div(
        F.log_softmax(student, dim=1),
        F.softmax(teacher, dim=1),
        reduction="batchmean",
    ) * float(temperature * temperature)


def cwd_weight_alignment_loss(
    head,
    current_class_ids: Sequence[int],
) -> torch.Tensor:
    current = [int(c) for c in current_class_ids]
    if not current:
        raise ValueError("current_class_ids must not be empty")
    current_set = set(current)
    all_ids = list(range(head.n_classes))
    old = [class_id for class_id in all_ids if class_id not in current_set]
    if not old:
        return head.fc.weight.sum() * 0.0

    device = head.fc.weight.device
    old_idx = torch.tensor(old, dtype=torch.long, device=device)
    new_idx = torch.tensor(current, dtype=torch.long, device=device)
    old_norm = head.fc.weight.index_select(0, old_idx).norm(dim=1).mean()
    new_norm = head.fc.weight.index_select(0, new_idx).norm(dim=1).mean()
    return (old_norm - new_norm).pow(2)


def train_task_cwd(
    *,
    head,
    buffer: CwDFeatureBuffer,
    feats: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: Sequence[int],
    current_class_ids: Sequence[int],
    n_epochs: int,
    batch_size: int,
    lr: float,
    ce_weight: float,
    consistency_weight: float,
    war_weight: float,
    temperature: float,
    replay_ratio: float,
    device: str,
) -> None:
    if replay_ratio < 0:
        raise ValueError("replay_ratio must be non-negative")

    head.to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(feats, labels),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    replay_n = int(round(batch_size * replay_ratio))

    for _epoch in range(n_epochs):
        head.train()
        for f_batch, y_batch in loader:
            f_batch = f_batch.to(device)
            y_batch = y_batch.to(device)
            teacher_logits = None
            teacher_mask = None

            if replay_n > 0:
                replay = buffer.sample(replay_n)
                if replay is not None:
                    replay_feats, replay_labels, teacher_logits, teacher_mask = replay
                    f_batch = torch.cat([f_batch, replay_feats.to(device)], dim=0)
                    y_batch = torch.cat([y_batch, replay_labels.to(device)], dim=0)

            optimizer.zero_grad(set_to_none=True)
            logits = head(f_batch)
            loss = logits.sum() * 0.0
            if ce_weight > 0:
                loss = loss + float(ce_weight) * _scoped_cross_entropy(
                    logits,
                    y_batch,
                    seen_class_ids,
                )
            if (
                consistency_weight > 0
                and teacher_logits is not None
                and teacher_mask is not None
                and teacher_logits.numel() > 0
            ):
                replay_logits = logits[-teacher_logits.shape[0] :]
                loss = loss + float(consistency_weight) * cwd_consistency_loss(
                    replay_logits,
                    teacher_logits,
                    teacher_mask,
                    temperature=temperature,
                )
            if war_weight > 0:
                loss = loss + float(war_weight) * cwd_weight_alignment_loss(
                    head,
                    current_class_ids,
                )
            loss.backward()
            optimizer.step()

    head.eval()
    head.to("cpu")


@torch.no_grad()
def extract_teacher_logits(
    head,
    feats: torch.Tensor,
    device: str,
    *,
    batch_size: int = 256,
) -> torch.Tensor:
    head.eval()
    head.to(device)
    rows: List[torch.Tensor] = []
    for start in range(0, feats.shape[0], batch_size):
        rows.append(head(feats[start:start + batch_size].to(device)).detach().cpu())
    head.to("cpu")
    return torch.cat(rows) if rows else torch.empty((0, head.n_classes))


def replay_only_calibrate_cwd_head(
    *,
    head,
    buffer: CwDFeatureBuffer,
    steps: int,
    batch_size: int,
    lr: float,
    device: str,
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
        feats, labels, _teacher_logits, _teacher_mask = replay
        feats = feats.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(feats), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
    head.to("cpu")
