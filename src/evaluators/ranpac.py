"""RanPAC-style analytic classifier for frozen feature Class-IL baselines."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Sequence

import torch
import torch.nn.functional as F


class RanPACClassifier:
    """Random projection + analytic ridge classifier.

    This is the phase-2 RanPAC setting: frozen features are passed through a
    frozen random projection and nonlinearity; sufficient statistics are
    accumulated incrementally and the classifier is recomputed by ridge solve.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        class_count_total: int,
        projection_dim: int = 4096,
        seed: int = 0,
        ridge: float = 1.0,
        ridge_mode: str = "fixed",
        activation: str = "relu",
        projection_scale: str = "sqrt_dim",
        normalize_input: bool = False,
    ) -> None:
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if class_count_total <= 0:
            raise ValueError("class_count_total must be positive")
        if projection_dim < 0:
            raise ValueError("projection_dim must be non-negative")
        if ridge < 0:
            raise ValueError("ridge must be non-negative")
        if ridge_mode not in ("fixed", "auto"):
            raise ValueError("ridge_mode must be one of: fixed, auto")
        if activation not in ("relu", "none"):
            raise ValueError("activation must be one of: relu, none")
        if projection_scale not in ("sqrt_dim", "source"):
            raise ValueError("projection_scale must be one of: sqrt_dim, source")

        self.input_dim = int(input_dim)
        self.class_count_total = int(class_count_total)
        self.projection_dim = int(projection_dim) if projection_dim > 0 else int(input_dim)
        self.ridge = float(ridge)
        self.ridge_mode = ridge_mode
        self.activation = activation
        self.projection_scale = projection_scale
        self.normalize_input = bool(normalize_input)
        self.current_ridge = float(ridge)
        self.seen_class_ids: set[int] = set()

        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        if projection_dim > 0:
            scale = 1.0 / math.sqrt(input_dim) if projection_scale == "sqrt_dim" else 1.0
            self.random_projection = (
                torch.randn(input_dim, projection_dim, generator=generator).float() * scale
            )
        else:
            self.random_projection = None

        self.g = torch.zeros(self.projection_dim, self.projection_dim, dtype=torch.float32)
        self.q = torch.zeros(self.class_count_total, self.projection_dim, dtype=torch.float32)
        self.weights = torch.zeros_like(self.q)

    def transform(self, features: torch.Tensor, *, chunk_size: int = 2048) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"features must have shape [N, {self.input_dim}]")
        parts = []
        for start in range(0, features.shape[0], chunk_size):
            batch = features[start : start + chunk_size].float().cpu()
            if self.normalize_input:
                batch = F.normalize(batch, dim=1)
            if self.random_projection is not None:
                batch = batch @ self.random_projection
            if self.activation == "relu":
                batch = F.relu(batch)
            parts.append(batch)
        return torch.cat(parts, dim=0) if parts else torch.empty(0, self.projection_dim)

    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
            raise ValueError("labels must have shape [N] and match features")
        if labels.numel() == 0:
            return
        labels = labels.long().cpu()
        if int(labels.min().item()) < 0 or int(labels.max().item()) >= self.class_count_total:
            raise ValueError("labels contain class ids outside classifier range")

        projected = self.transform(features)
        self.g += projected.T @ projected
        self.q.index_add_(0, labels, projected)
        self.seen_class_ids.update(int(label) for label in labels.tolist())

        if self.ridge_mode == "auto":
            self.current_ridge = self._select_ridge(projected, labels)
        else:
            self.current_ridge = self.ridge
        self._solve_weights()

    def _select_ridge(self, projected: torch.Tensor, labels: torch.Tensor) -> float:
        if projected.shape[0] < 4:
            return self.ridge
        split = int(projected.shape[0] * 0.8)
        split = max(1, min(split, projected.shape[0] - 1))
        train_h = projected[:split]
        train_y = labels[:split]
        val_h = projected[split:]
        val_y = labels[split:]
        if val_h.numel() == 0:
            return self.ridge

        train_g = train_h.T @ train_h
        train_q = torch.zeros_like(self.q)
        train_q.index_add_(0, train_y, train_h)
        target = torch.zeros(val_h.shape[0], self.class_count_total, dtype=torch.float32)
        target.scatter_(1, val_y.view(-1, 1), 1.0)
        eye = torch.eye(self.projection_dim, dtype=torch.float32)
        candidates = [10.0**power for power in range(-8, 9)]
        best_ridge = self.ridge
        best_loss = float("inf")
        for candidate in candidates:
            try:
                weights_t = torch.linalg.solve(
                    train_g + float(candidate) * eye,
                    train_q.T,
                )
            except RuntimeError:
                continue
            pred = val_h @ weights_t
            loss = F.mse_loss(pred, target).item()
            if loss < best_loss:
                best_loss = loss
                best_ridge = float(candidate)
        return best_ridge

    def _solve_weights(self) -> None:
        eye = torch.eye(self.projection_dim, dtype=torch.float32)
        ridge = max(float(self.current_ridge), 1e-12)
        try:
            weights_t = torch.linalg.solve(self.g + ridge * eye, self.q.T)
        except RuntimeError:
            weights_t = torch.linalg.solve(self.g + (ridge * 10.0 + 1e-6) * eye, self.q.T)
        self.weights = weights_t.T.contiguous()

    def predict(
        self,
        features: torch.Tensor,
        *,
        allowed_class_ids: Optional[Iterable[int]] = None,
    ) -> torch.Tensor:
        if not self.seen_class_ids:
            raise ValueError("classifier has not seen any classes")
        if allowed_class_ids is None:
            class_ids = sorted(self.seen_class_ids)
        else:
            allowed = {int(class_id) for class_id in allowed_class_ids}
            class_ids = [class_id for class_id in sorted(self.seen_class_ids) if class_id in allowed]
        if not class_ids:
            raise ValueError("no seen classes remain after allowed_class_ids filter")
        projected = self.transform(features)
        class_idx = torch.tensor(class_ids, dtype=torch.long)
        scores = projected @ self.weights.index_select(0, class_idx).T
        pred_local = scores.argmax(dim=1)
        return torch.tensor([class_ids[int(i)] for i in pred_local], dtype=torch.long)

    def evaluate(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        *,
        allowed_class_ids: Optional[Iterable[int]] = None,
    ) -> float:
        if labels.numel() == 0:
            return 0.0
        preds = self.predict(features, allowed_class_ids=allowed_class_ids)
        return 100.0 * (preds == labels.cpu().long()).float().mean().item()

    @property
    def classifier_mb(self) -> float:
        total_params = (
            self.g.numel()
            + self.q.numel()
            + self.weights.numel()
            + (0 if self.random_projection is None else self.random_projection.numel())
        )
        return total_params * 4.0 / 1e6

    @property
    def seen_classes(self) -> Sequence[int]:
        return tuple(sorted(self.seen_class_ids))
