"""Weight Alignment for trainable linear Class-IL heads.

Implements the post-training FC-weight correction from
"Maintaining Discrimination and Fairness in Class Incremental Learning".
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


def _linear_from_head(head: nn.Module) -> nn.Linear:
    fc = getattr(head, "fc", None)
    if isinstance(fc, nn.Linear):
        return fc
    if isinstance(head, nn.Linear):
        return head
    raise TypeError("WA expects a linear head or a head with an nn.Linear .fc")


@torch.no_grad()
def apply_weight_alignment(
    head: nn.Module,
    old_class_ids: Sequence[int],
    new_class_ids: Sequence[int],
    *,
    eps: float = 1e-12,
) -> dict:
    """Scale new-class weight vectors to match the mean old-class norm.

    WA uses
    ``gamma = mean(||w_old||_2) / mean(||w_new||_2)``
    and replaces ``w_new`` with ``gamma * w_new``. Bias terms are left
    unchanged, matching the original classifier-weight correction.
    """

    fc = _linear_from_head(head)
    weight = fc.weight
    n_classes = int(weight.shape[0])
    old_ids = sorted({int(c) for c in old_class_ids})
    new_ids = sorted({int(c) for c in new_class_ids})
    if not new_ids:
        return {"applied": False, "reason": "empty_new_class_ids"}
    if old_ids and (min(old_ids) < 0 or max(old_ids) >= n_classes):
        raise ValueError("old_class_ids must refer to existing classifier rows")
    if min(new_ids) < 0 or max(new_ids) >= n_classes:
        raise ValueError("new_class_ids must refer to existing classifier rows")
    overlap = set(old_ids).intersection(new_ids)
    if overlap:
        raise ValueError("old_class_ids and new_class_ids must be disjoint")

    if not old_ids:
        return {
            "applied": False,
            "reason": "no_old_classes",
            "n_old": 0,
            "n_new": len(new_ids),
        }

    device = weight.device
    old_idx = torch.tensor(old_ids, dtype=torch.long, device=device)
    new_idx = torch.tensor(new_ids, dtype=torch.long, device=device)
    old_norm_mean = weight.index_select(0, old_idx).norm(p=2, dim=1).mean()
    new_norm_mean = weight.index_select(0, new_idx).norm(p=2, dim=1).mean()
    if float(new_norm_mean.item()) <= eps:
        return {
            "applied": False,
            "reason": "zero_new_weight_norm",
            "n_old": len(old_ids),
            "n_new": len(new_ids),
            "old_norm_mean": round(float(old_norm_mean.item()), 8),
            "new_norm_mean_before": round(float(new_norm_mean.item()), 8),
        }

    gamma = old_norm_mean / new_norm_mean
    weight.index_copy_(0, new_idx, weight.index_select(0, new_idx) * gamma)
    new_norm_after = weight.index_select(0, new_idx).norm(p=2, dim=1).mean()
    return {
        "applied": True,
        "method": "cvpr2020_weight_alignment",
        "scope": "new_class_weights_only",
        "bias": "unchanged",
        "n_old": len(old_ids),
        "n_new": len(new_ids),
        "old_class_ids": old_ids,
        "new_class_ids": new_ids,
        "old_norm_mean": round(float(old_norm_mean.item()), 8),
        "new_norm_mean_before": round(float(new_norm_mean.item()), 8),
        "new_norm_mean_after": round(float(new_norm_after.item()), 8),
        "gamma": round(float(gamma.item()), 8),
    }
