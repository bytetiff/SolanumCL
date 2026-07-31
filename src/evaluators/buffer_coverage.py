
from __future__ import annotations

from typing import Dict

import torch

from src.models.sgfr_buffer import SGFRBuffer, build_class_basis


def compute_class_coverage(
    all_features:    torch.Tensor,
    buffer_features: torch.Tensor,
    k_star:          int,
) -> float:
    V_k = build_class_basis(all_features, k_star)  # [768, k_star]

    proj_all = all_features.float()    @ V_k        # [N, k_star]
    proj_buf = buffer_features.float() @ V_k        # [b, k_star]

    norm_all = torch.norm(proj_all).item()
    norm_buf = torch.norm(proj_buf).item()

    if norm_all < 1e-8:
        return 0.0

    return float(min(norm_buf / norm_all, 1.0))


def compute_buffer_coverage(
    buffer: SGFRBuffer,
    class_all_features: Dict[int, torch.Tensor],
) -> Dict[str, float]:
    per_class: Dict[int, float] = {}

    for class_id, buf_data in buffer.buffer.items():
        if class_id not in class_all_features:
            continue

        all_feats = class_all_features[class_id].float()
        buf_feats = buf_data['features'].float()
        k_star    = buffer.k_star_map.get(class_id, 5)

        per_class[class_id] = compute_class_coverage(all_feats, buf_feats, k_star)

    mean_cov = sum(per_class.values()) / max(len(per_class), 1)

    return {'per_class': per_class, 'mean': mean_cov}