from __future__ import annotations

import math
from typing import Optional, Sequence

import torch


def _adaptive_head_alignment_steps(
    gap: float,
    gap_low: float,
    gap_high: float,
    max_steps: int,
) -> tuple[int, float]:
    if gap_high <= gap_low:
        raise ValueError("head_alignment_gap_high must be greater than head_alignment_gap_low")
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if max_steps == 0:
        return 0, 0.0

    scale = (float(gap) - float(gap_low)) / (float(gap_high) - float(gap_low))
    scale = max(0.0, min(1.0, scale))
    return int(math.ceil(scale * max_steps)), scale


@torch.no_grad()
def _evaluate_head_features_detailed(
    head,
    feats: torch.Tensor,
    labels: torch.Tensor,
    device: str,
    *,
    batch_size: int = 256,
    allowed_class_ids: Optional[Sequence[int]] = None,
) -> dict:
    if feats.numel() == 0 or labels.numel() == 0:
        return {
            "accuracy": 0.0,
            "mean_margin": 0.0,
            "positive_margin_rate": 0.0,
            "margins": [],
        }

    head.eval()
    head.to(device)
    preds_list = []
    margins: list[float] = []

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

    for start in range(0, feats.shape[0], batch_size):
        feats_b = feats[start:start + batch_size].to(device)
        labels_b = labels[start:start + batch_size].to(device)
        logits = head(feats_b).float()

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
                margins.append(float("inf"))
            else:
                margins.append((y_score - row.index_select(0, rivals).max()).item())

    preds = torch.cat(preds_list) if preds_list else torch.empty(0, dtype=torch.long)
    head.to("cpu")
    acc = 100.0 * (preds == labels.cpu()).float().mean().item() if preds.numel() else 0.0
    finite_margins = [m for m in margins if math.isfinite(m)]
    mean_margin = sum(finite_margins) / len(finite_margins) if finite_margins else 0.0
    pos_rate = (
        100.0 * sum(1 for m in finite_margins if m > 0.0) / len(finite_margins)
        if finite_margins
        else 0.0
    )
    return {
        "accuracy": acc,
        "mean_margin": mean_margin,
        "positive_margin_rate": pos_rate,
        "margins": margins,
    }
