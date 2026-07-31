from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class CeCRFeatureBuffer:
    """Feature replay memory with class-focused sampling and class-mean pruning."""

    def __init__(self, capacity: int, *, seed: int = 0):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._rng = random.Random(seed)
        self._features: List[torch.Tensor] = []
        self._labels: List[int] = []
        self._correct: List[bool] = []
        self._order: List[int] = []
        self._n_seen = 0
        self._class_means: Dict[int, torch.Tensor] = {}
        self._class_seen_counts: Dict[int, int] = {}
        self._class_cycle: List[int] = []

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
        correct_flags: Sequence[bool] | torch.Tensor,
    ) -> None:
        flags = [
            bool(flag)
            for flag in (
                correct_flags.cpu().tolist()
                if isinstance(correct_flags, torch.Tensor)
                else correct_flags
            )
        ]
        if len(flags) != int(labels.numel()):
            raise ValueError("correct_flags length must match labels length")

        for feat, label, is_correct in zip(feats.cpu(), labels.cpu().tolist(), flags):
            class_id = int(label)
            feat = feat.detach().cpu().float().clone()
            self._update_running_mean(class_id, feat)
            self._features.append(feat)
            self._labels.append(class_id)
            self._correct.append(is_correct)
            self._order.append(self._n_seen)
            self._n_seen += 1
        self._rebalance()
        self._class_cycle = [c for c in self._class_cycle if c in set(self._labels)]

    def sample(self, n: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if n <= 0 or len(self) == 0:
            return None
        target = min(int(n), len(self))
        selected: List[int] = []
        while len(selected) < target:
            if not self._class_cycle:
                classes = self.class_ids
                self._rng.shuffle(classes)
                self._class_cycle = classes
            class_id = self._class_cycle.pop(0)
            indices = [i for i, label in enumerate(self._labels) if label == class_id]
            if not indices:
                continue
            selected.append(self._rng.choice(indices))

        feats = torch.stack([self._features[i] for i in selected])
        labels = torch.tensor([self._labels[i] for i in selected], dtype=torch.long)
        return feats, labels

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
                    not self._correct[i],
                    float(torch.norm(self._features[i] - mean).item()),
                    self._order[i],
                ),
            )
            keep.update(ranked[: quotas[class_id]])

        ordered_keep = [i for i in range(len(self._features)) if i in keep]
        self._features = [self._features[i] for i in ordered_keep]
        self._labels = [self._labels[i] for i in ordered_keep]
        self._correct = [self._correct[i] for i in ordered_keep]
        self._order = [self._order[i] for i in ordered_keep]


def cecr_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: Sequence[int],
    *,
    ce_weight: float = 1.0,
    cecr_weight: float = 1.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not seen_class_ids:
        raise ValueError("seen_class_ids must not be empty")

    device = logits.device
    class_ids = [int(class_id) for class_id in seen_class_ids]
    class_idx = torch.tensor(class_ids, dtype=torch.long, device=device)
    scoped_logits = logits.index_select(1, class_idx) / float(temperature)
    id_to_local = {class_id: idx for idx, class_id in enumerate(class_ids)}
    local_labels = torch.tensor(
        [id_to_local[int(label.item())] for label in labels],
        dtype=torch.long,
        device=device,
    )

    loss = torch.zeros((), dtype=scoped_logits.dtype, device=device)
    if ce_weight > 0:
        loss = loss + float(ce_weight) * F.cross_entropy(scoped_logits, local_labels)
    if cecr_weight > 0:
        targets = torch.zeros_like(scoped_logits)
        targets.scatter_(1, local_labels.unsqueeze(1), 1.0)
        loss = loss + float(cecr_weight) * F.binary_cross_entropy_with_logits(
            scoped_logits,
            targets,
        )
    return loss


def train_task_cecr(
    *,
    head,
    buffer: CeCRFeatureBuffer,
    feats: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: Sequence[int],
    n_epochs: int,
    batch_size: int,
    lr: float,
    ce_weight: float,
    cecr_weight: float,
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

            if replay_n > 0:
                replay = buffer.sample(replay_n)
                if replay is not None:
                    replay_feats, replay_labels = replay
                    f_batch = torch.cat([f_batch, replay_feats.to(device)], dim=0)
                    y_batch = torch.cat([y_batch, replay_labels.to(device)], dim=0)

            optimizer.zero_grad(set_to_none=True)
            logits = head(f_batch)
            loss = cecr_loss(
                logits,
                y_batch,
                seen_class_ids,
                ce_weight=ce_weight,
                cecr_weight=cecr_weight,
                temperature=temperature,
            )
            loss.backward()
            optimizer.step()

    head.eval()
    head.to("cpu")


@torch.no_grad()
def predict_correct_features(
    head,
    feats: torch.Tensor,
    labels: torch.Tensor,
    device: str,
    *,
    batch_size: int = 256,
) -> torch.Tensor:
    head.eval()
    head.to(device)
    flags: List[torch.Tensor] = []
    for start in range(0, feats.shape[0], batch_size):
        logits = head(feats[start:start + batch_size].to(device))
        preds = logits.argmax(dim=1).cpu()
        flags.append(preds == labels[start:start + batch_size].cpu())
    head.to("cpu")
    return torch.cat(flags) if flags else torch.empty(0, dtype=torch.bool)


def replay_only_calibrate_cecr_head(
    *,
    head,
    buffer: CeCRFeatureBuffer,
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
        feats, labels = replay
        feats = feats.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(feats), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
    head.to("cpu")
