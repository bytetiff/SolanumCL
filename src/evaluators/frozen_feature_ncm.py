"""Nearest-class-mean utilities for frozen feature diagnostics."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import torch
import torch.nn.functional as F


def compute_ncm_prototypes(
    features: torch.Tensor,
    labels: torch.Tensor,
    class_ids: Iterable[int],
    *,
    metric: str = "cosine",
) -> Dict[int, torch.Tensor]:
    """Compute one prototype per class from precomputed features."""
    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be one of: cosine, euclidean")
    if features.ndim != 2:
        raise ValueError("features must have shape [N, D]")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("labels must have shape [N] and match features")

    prototypes: Dict[int, torch.Tensor] = {}
    labels = labels.long()
    for class_id in class_ids:
        class_id = int(class_id)
        mask = labels == class_id
        if not bool(mask.any()):
            continue
        proto = features[mask].float().mean(dim=0)
        if metric == "cosine":
            proto = F.normalize(proto, dim=0)
        prototypes[class_id] = proto.cpu()
    return prototypes


def predict_ncm(
    features: torch.Tensor,
    prototypes: Dict[int, torch.Tensor],
    *,
    metric: str = "cosine",
    allowed_class_ids: Optional[Iterable[int]] = None,
) -> torch.Tensor:
    """Predict labels by nearest prototype among all or allowed classes."""
    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be one of: cosine, euclidean")
    if features.ndim != 2:
        raise ValueError("features must have shape [N, D]")
    if not prototypes:
        raise ValueError("prototypes must not be empty")

    if allowed_class_ids is None:
        class_ids: List[int] = sorted(prototypes)
    else:
        allowed = set(int(class_id) for class_id in allowed_class_ids)
        class_ids = [class_id for class_id in sorted(prototypes) if class_id in allowed]
    if not class_ids:
        raise ValueError("no prototypes remain after applying allowed_class_ids")

    proto_matrix = torch.stack([prototypes[class_id] for class_id in class_ids]).float()
    features = features.float()
    if metric == "cosine":
        scores = F.normalize(features, dim=1) @ proto_matrix.T
        pred_local = scores.argmax(dim=1)
    else:
        distances = torch.cdist(features, proto_matrix)
        pred_local = distances.argmin(dim=1)
    return torch.tensor([class_ids[int(i)] for i in pred_local], dtype=torch.long)


def evaluate_ncm_features(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: Dict[int, torch.Tensor],
    *,
    metric: str = "cosine",
    allowed_class_ids: Optional[Iterable[int]] = None,
) -> float:
    """Return accuracy in percent for features classified by NCM."""
    if labels.numel() == 0:
        return 0.0
    preds = predict_ncm(
        features,
        prototypes,
        metric=metric,
        allowed_class_ids=allowed_class_ids,
    )
    return 100.0 * (preds == labels.cpu().long()).float().mean().item()


def summarize_r_matrix(r_matrix: List[List[Optional[float]]]) -> dict:
    """Compute standard CL summary metrics from a lower-triangular R matrix."""
    t_done = len(r_matrix)
    if t_done == 0:
        return {"accuracy": {}, "avg_acc": 0.0, "bwt": 0.0, "forgetting": {}, "avg_forgetting": 0.0}

    final_col = t_done - 1
    accuracy = {
        f"task_{i:02d}": round(float(r_matrix[i][final_col]), 3)
        for i in range(t_done)
        if r_matrix[i][final_col] is not None
    }
    avg_acc = sum(accuracy.values()) / len(accuracy) if accuracy else 0.0

    bwt_vals = [
        float(r_matrix[i][final_col]) - float(r_matrix[i][i])
        for i in range(t_done - 1)
        if r_matrix[i][final_col] is not None and r_matrix[i][i] is not None
    ]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    forgetting = {}
    for i in range(t_done - 1):
        vals = [
            float(r_matrix[i][k])
            for k in range(i, t_done)
            if r_matrix[i][k] is not None
        ]
        if vals and r_matrix[i][final_col] is not None:
            forgetting[f"task_{i:02d}"] = round(
                max(0.0, max(vals) - float(r_matrix[i][final_col])),
                3,
            )
    avg_forgetting = (
        sum(forgetting.values()) / len(forgetting)
        if forgetting
        else 0.0
    )
    return {
        "accuracy": accuracy,
        "avg_acc": round(avg_acc, 5),
        "bwt": round(bwt, 3),
        "forgetting": forgetting,
        "avg_forgetting": round(avg_forgetting, 3),
    }
