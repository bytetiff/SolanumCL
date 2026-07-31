"""Feature replay buffer utilities for SGFR.

The buffer stores frozen 768-dimensional feature vectors, builds per-class SVD
bases, supports multiple exemplar-selection strategies, and serves replay
batches with either uniform or task-balanced sampling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


def load_k_star_map(summary_table_path: Path) -> Dict[str, int]:
    """Load per-dataset k-star values from an anisotropy summary table."""
    target = 's3b2_p2'
    with open(summary_table_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if parts and parts[0] == target:
                return {
                    'PlantVillage':  int(parts[1]),
                    'PlantDoc':      int(parts[3]),
                    'TomatoVillage': int(parts[5]),
                }
    raise ValueError(f"Layer {target} was not found in {summary_table_path}")


def compute_budgets_proportional(
    class_sizes: Dict[int, int],
    B_total: int,
    k_star_map: Dict[int, int],
) -> Dict[int, int]:
    """Allocate a fixed task budget across classes using log class size."""
    import math

    ids   = list(class_sizes.keys())
    raws  = {cid: math.log(class_sizes[cid] + 1) for cid in ids}
    total = sum(raws.values())

    budgets = {cid: int(B_total * raws[cid] / total) for cid in ids}

    remainder = B_total - sum(budgets.values())
    fracs = sorted(ids,
                   key=lambda cid: (B_total * raws[cid] / total) - budgets[cid],
                   reverse=True)
    for cid in fracs[:remainder]:
        budgets[cid] += 1

    for cid in ids:
        b_min = k_star_map.get(cid, 1) + 1
        b_max = class_sizes[cid]
        budgets[cid] = max(b_min, min(b_max, budgets[cid]))

    return budgets


def compute_adaptive_kstar(
    features: torch.Tensor,
    min_k: int = 2,
    max_k: int = 30,
    gap_ratio: float = 0.1,
    variance_threshold: float = 0.95,
) -> int:
    """Estimate class subspace rank from singular values."""
    features = features.float()
    S = torch.linalg.svdvals(features)
    S = S[:min(max_k + 2, len(S))]

    for k in range(min_k, min(len(S) - 1, max_k)):
        if S[k + 1] / (S[k] + 1e-8) < gap_ratio:
            return k + 1

    total  = (S ** 2).sum()
    cumvar = (S ** 2).cumsum(0)
    for k in range(min_k, len(S)):
        if cumvar[k] / (total + 1e-8) >= variance_threshold:
            return k + 1

    return min(max_k, len(S))


def build_class_basis(features: torch.Tensor, k_star: int) -> torch.Tensor:
    """Return the top-k right singular vectors for a class feature matrix."""
    features = features.float()
    _, _, Vt = torch.linalg.svd(features, full_matrices=False)  # Vt: [min(N,768), 768]
    k = min(k_star, Vt.shape[0])
    return Vt[:k].T  # [768, k]


def compute_svd_criterion(z: torch.Tensor, V_k: torch.Tensor) -> torch.Tensor:
    """Score samples by squared alignment with a class SVD subspace."""
    z_norm = F.normalize(z.float(), p=2, dim=-1)   # [B, 768]
    proj   = z_norm @ V_k                           # [B, k_star]
    return (proj ** 2).sum(dim=-1)                  # [B]


def normalize_score_01(scores: torch.Tensor) -> torch.Tensor:
    """Map scores to [0, 1] without changing their order."""
    scores = scores.float()
    if scores.numel() == 0:
        return scores
    lo, hi = scores.min(), scores.max()
    return (scores - lo) / (hi - lo + 1e-8)


def compute_geometric_criterion(
    z_candidates: torch.Tensor,
    z_buffer: Optional[torch.Tensor],
    V_k: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Score samples by distance from already selected buffer features."""
    if z_buffer is None or z_buffer.shape[0] == 0:
        return torch.ones(z_candidates.shape[0])

    if V_k is not None:
        z_c = z_candidates.float() @ V_k   # [B, k_star]
        z_b = z_buffer.float()     @ V_k   # [M, k_star]
    else:
        z_c = z_candidates.float()
        z_b = z_buffer.float()

    dists = torch.cdist(z_c, z_b)          # [B, M]
    return dists.min(dim=-1).values         # [B]


def compute_utility(
    z_candidates: torch.Tensor,
    z_buffer: Optional[torch.Tensor],
    V_k: torch.Tensor,
    alpha: float = 0.5,
    proj_geom: bool = True,
) -> torch.Tensor:
    """Combine spectral alignment and geometric coverage into one score."""
    eps = 1e-8
    S_svd  = compute_svd_criterion(z_candidates, V_k)
    S_geom = compute_geometric_criterion(
        z_candidates, z_buffer,
        V_k=V_k if proj_geom else None,
    )

    g_min, g_max = S_geom.min(), S_geom.max()
    S_geom_norm  = (S_geom - g_min) / (g_max - g_min + eps)

    return alpha * S_svd + (1.0 - alpha) * S_geom_norm


def greedy_sgfr_selection(
    features:  torch.Tensor,
    labels:    torch.Tensor,
    V_k:       torch.Tensor,
    budget:    int,
    alpha:     float = 0.5,
    proj_geom: bool  = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Greedy spectral-geometric exemplar selection."""
    n = features.shape[0]
    budget = min(budget, n)

    remaining    = list(range(n))
    selected_idx: List[int] = []
    selected_utils: List[float] = []
    buffer_feats: Optional[torch.Tensor] = None

    for _ in range(budget):
        cands = features[remaining]                                        # [R, 768]
        U     = compute_utility(cands, buffer_feats, V_k,                 # [R]
                                alpha=alpha, proj_geom=proj_geom)

        best_local  = int(U.argmax().item())
        best_global = remaining[best_local]

        selected_idx.append(best_global)
        selected_utils.append(float(U[best_local].item()))
        remaining.pop(best_local)

        new_f = features[best_global : best_global + 1]  # [1, 768]
        buffer_feats = new_f if buffer_feats is None else \
                       torch.cat([buffer_feats, new_f], dim=0)

    sel       = torch.tensor(selected_idx,  dtype=torch.long)
    utils_sel = torch.tensor(selected_utils, dtype=torch.float32)
    return features[sel], labels[sel], utils_sel


def greedy_kcenter_selection(
    features: torch.Tensor,
    labels:   torch.Tensor,
    budget:   int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Greedy k-center selection in feature space."""
    n = features.shape[0]
    budget = min(budget, n)

    remaining    = list(range(n))
    selected_idx: List[int] = []
    selected_utils: List[float] = []
    buffer_feats: Optional[torch.Tensor] = None

    for _ in range(budget):
        cands  = features[remaining]
        S_geom = compute_geometric_criterion(cands, buffer_feats)

        best_local  = int(S_geom.argmax().item())
        best_global = remaining[best_local]

        selected_idx.append(best_global)
        selected_utils.append(float(S_geom[best_local].item()))
        remaining.pop(best_local)

        new_f = features[best_global : best_global + 1]
        buffer_feats = new_f if buffer_feats is None else \
                       torch.cat([buffer_feats, new_f], dim=0)

    sel       = torch.tensor(selected_idx,   dtype=torch.long)
    utils_sel = torch.tensor(selected_utils, dtype=torch.float32)
    return features[sel], labels[sel], utils_sel


class SGFRBuffer:
    """Per-class feature buffer used by SGFR and SGFR ablations."""

    def __init__(
        self,
        budget_per_class: int   = 50,
        strategy:         str   = 'sgfr',
        adaptive_kstar:   bool  = False,
        proj_geom:        bool  = False,
        weighted_replay:  bool  = False,
        alpha:            float = 0.5,
        balance:          str   = 'task',
        margin_weight:    float = 0.7,
        boundary_ratio:   float = 0.2,
    ):
        valid_strategies = (
            'sgfr',
            'kcenter',
            'random',
            'weighted_random',
            'spectral_weighted',
            'global_margin',
            'spectral_margin',
            'boundary_spectral',
            'gated_boundary_spectral',
            'soft_gated_boundary_spectral',
        )
        assert strategy in valid_strategies, \
            f"strategy must be one of {'|'.join(valid_strategies)}, got: {strategy}"
        assert balance in ('uniform', 'task'), \
            f"balance must be one of uniform|task, got: {balance}"
        if not 0.0 <= margin_weight <= 1.0:
            raise ValueError("margin_weight must be in [0, 1]")
        if not 0.0 <= boundary_ratio <= 1.0:
            raise ValueError("boundary_ratio must be in [0, 1]")
        self.budget_per_class = budget_per_class
        self.strategy         = strategy
        self.adaptive_kstar   = adaptive_kstar
        self.proj_geom        = proj_geom
        self.weighted_replay  = weighted_replay
        self.alpha            = alpha
        self.balance          = balance
        self.margin_weight    = margin_weight
        self.boundary_ratio   = boundary_ratio

        self.buffer:        Dict[int, Dict]         = {}
        self.bases:         Dict[int, torch.Tensor] = {}
        self.k_star_map:    Dict[int, int]          = {}
        self.class_to_task: Dict[int, int]          = {}


    def build_and_store(
        self,
        class_id: int,
        features: torch.Tensor,
        labels:   torch.Tensor,
        k_star:   int,
        merge:    bool = False,
        budget:   Optional[int] = None,
        task_idx: Optional[int] = None,
        selection_scores: Optional[torch.Tensor] = None,
        effective_boundary_ratio: Optional[float] = None,
    ) -> None:
        """Build the class basis, select exemplars, and store them."""
        features = features.float().cpu()
        labels   = labels.cpu()
        if selection_scores is not None:
            selection_scores = selection_scores.float().cpu()

        if merge and class_id in self.buffer:
            existing = self.buffer[class_id]
            features = torch.cat([existing['features'], features], dim=0)
            labels   = torch.cat([existing['labels'],   labels],   dim=0)

        if self.adaptive_kstar:
            k_star = compute_adaptive_kstar(features)

        # full_matrices=False: Vt [min(N,D), D], S [min(N,D)]
        _, S_full, Vt_full = torch.linalg.svd(features, full_matrices=False)
        k_use = min(k_star, Vt_full.shape[0])
        V_k   = Vt_full[:k_use].T   # [D, k]
        S_k   = S_full[:k_use]

        self.bases[class_id]     = V_k
        self.k_star_map[class_id] = k_star

        b = budget if budget is not None else self.budget_per_class
        n = features.shape[0]
        k_select = min(b, n)

        if selection_scores is not None and selection_scores.shape[0] != n:
            raise ValueError(
                f"selection_scores length must match features length: "
                f"{selection_scores.shape[0]} != {n}"
            )
        boundary_ratio = (
            self.boundary_ratio
            if effective_boundary_ratio is None
            else float(effective_boundary_ratio)
        )
        if not 0.0 <= boundary_ratio <= 1.0:
            raise ValueError("effective_boundary_ratio must be in [0, 1]")

        if self.strategy == 'random':
            idx        = torch.randperm(n)[:k_select]
            sel_feats  = features[idx]
            sel_labels = labels[idx]
            sel_utils  = torch.ones(len(idx))
            sel_sources = torch.zeros(len(idx), dtype=torch.long)

        elif self.strategy == 'weighted_random':
            S_svd = compute_svd_criterion(features, V_k)  # [N]
            probs = S_svd / (S_svd.sum() + 1e-8)
            idx = torch.multinomial(probs, k_select, replacement=False)
            sel_feats  = features[idx]
            sel_labels = labels[idx]
            sel_utils  = S_svd[idx]
            sel_sources = torch.zeros(len(idx), dtype=torch.long)

        elif self.strategy == 'spectral_weighted':
            sigma_sq      = S_k ** 2
            sigma_sq_norm = sigma_sq / (sigma_sq.sum() + 1e-8)

            z_norm     = F.normalize(features.float(), p=2, dim=-1)  # [N, 768]
            proj       = z_norm @ V_k                                 # [N, k]
            S_spectral = (proj ** 2 * sigma_sq_norm).sum(dim=-1)      # [N]

            probs = S_spectral / (S_spectral.sum() + 1e-8)
            idx   = torch.multinomial(probs, k_select, replacement=False)
            sel_feats  = features[idx]
            sel_labels = labels[idx]
            sel_utils  = S_spectral[idx]
            sel_sources = torch.zeros(len(idx), dtype=torch.long)

        elif self.strategy == 'global_margin':
            if selection_scores is None:
                raise ValueError("global_margin strategy requires selection_scores")
            scores = normalize_score_01(selection_scores)
            idx = torch.topk(scores, k_select, largest=True).indices
            sel_feats  = features[idx]
            sel_labels = labels[idx]
            sel_utils  = scores[idx]
            sel_sources = torch.ones(len(idx), dtype=torch.long)

        elif self.strategy == 'spectral_margin':
            if selection_scores is None:
                raise ValueError("spectral_margin strategy requires selection_scores")

            sigma_sq      = S_k ** 2
            sigma_sq_norm = sigma_sq / (sigma_sq.sum() + 1e-8)
            z_norm        = F.normalize(features.float(), p=2, dim=-1)
            proj          = z_norm @ V_k
            S_spectral    = (proj ** 2 * sigma_sq_norm).sum(dim=-1)

            margin_scores = normalize_score_01(selection_scores)
            spectral      = normalize_score_01(S_spectral)
            hybrid        = self.margin_weight * margin_scores + (
                1.0 - self.margin_weight
            ) * spectral

            idx = torch.topk(hybrid, k_select, largest=True).indices
            sel_feats  = features[idx]
            sel_labels = labels[idx]
            sel_utils  = hybrid[idx]
            sel_sources = torch.ones(len(idx), dtype=torch.long)

        elif self.strategy in (
            'boundary_spectral',
            'gated_boundary_spectral',
            'soft_gated_boundary_spectral',
        ):
            if self.strategy == 'boundary_spectral' and selection_scores is None:
                raise ValueError("boundary_spectral strategy requires selection_scores")
            if boundary_ratio > 0.0 and selection_scores is None:
                raise ValueError(
                    f"{self.strategy} strategy requires selection_scores "
                    "when effective_boundary_ratio > 0"
                )

            sigma_sq      = S_k ** 2
            sigma_sq_norm = sigma_sq / (sigma_sq.sum() + 1e-8)
            z_norm        = F.normalize(features.float(), p=2, dim=-1)
            proj          = z_norm @ V_k
            S_spectral    = (proj ** 2 * sigma_sq_norm).sum(dim=-1)

            boundary_scores = (
                normalize_score_01(selection_scores)
                if selection_scores is not None
                else torch.zeros(n, dtype=torch.float32)
            )
            n_boundary = min(k_select, int(round(k_select * boundary_ratio)))
            selected_parts: List[torch.Tensor] = []
            source_parts: List[torch.Tensor] = []

            if n_boundary > 0:
                boundary_idx = torch.topk(
                    boundary_scores,
                    n_boundary,
                    largest=True,
                ).indices
                selected_parts.append(boundary_idx)
                source_parts.append(torch.ones(n_boundary, dtype=torch.long))

            n_spectral = k_select - n_boundary
            if n_spectral > 0:
                selected_mask = torch.zeros(n, dtype=torch.bool)
                if selected_parts:
                    selected_mask[torch.cat(selected_parts)] = True
                remaining = torch.arange(n)[~selected_mask]
                spectral_pool = S_spectral[remaining]
                pool_sum = spectral_pool.sum()
                if pool_sum <= 0:
                    probs = torch.ones_like(spectral_pool) / max(1, spectral_pool.numel())
                else:
                    probs = spectral_pool / (pool_sum + 1e-8)
                spectral_local = torch.multinomial(
                    probs,
                    min(n_spectral, remaining.numel()),
                    replacement=False,
                )
                spectral_idx = remaining[spectral_local]
                selected_parts.append(spectral_idx)
                source_parts.append(torch.zeros(len(spectral_idx), dtype=torch.long))

            idx = torch.cat(selected_parts) if selected_parts else torch.empty(0, dtype=torch.long)
            sel_feats  = features[idx]
            sel_labels = labels[idx]
            sel_utils  = torch.maximum(boundary_scores[idx], normalize_score_01(S_spectral)[idx])
            sel_sources = torch.cat(source_parts) if source_parts else torch.empty(0, dtype=torch.long)

        elif self.strategy == 'kcenter':
            sel_feats, sel_labels, sel_utils = greedy_kcenter_selection(
                features, labels, b
            )
            sel_sources = torch.zeros(len(sel_utils), dtype=torch.long)

        else:  # SGFR and SGFR-A strategies.
            sel_feats, sel_labels, sel_utils = greedy_sgfr_selection(
                features, labels, V_k, b,
                alpha=self.alpha,
                proj_geom=self.proj_geom,      # [B]
            )
            sel_sources = torch.zeros(len(sel_utils), dtype=torch.long)

        self.buffer[class_id] = {
            'features': sel_feats.cpu(),
            'labels':   sel_labels.cpu(),
            'utility':  sel_utils.cpu(),
            'selection_source': sel_sources.cpu(),
        }
        if task_idx is not None and class_id not in self.class_to_task:
            self.class_to_task[class_id] = task_idx

    def get_replay_batch(
        self, batch_size: int
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Return a replay mini-batch of buffered features and labels."""
        if not self.buffer:
            return None

        if self.balance == 'task' and self.class_to_task:
            task_groups: Dict[int, List[int]] = {}
            for class_id in self.buffer:
                t = self.class_to_task.get(class_id, 0)
                task_groups.setdefault(t, []).append(class_id)
            tasks = list(task_groups.keys())

            sampled_feats:  List[torch.Tensor] = []
            sampled_labels: List[torch.Tensor] = []
            for _ in range(batch_size):
                t   = tasks[torch.randint(len(tasks),   (1,)).item()]
                cls = task_groups[t][torch.randint(len(task_groups[t]), (1,)).item()]
                buf = self.buffer[cls]
                i   = torch.randint(buf['features'].shape[0], (1,)).item()
                sampled_feats.append(buf['features'][i])
                sampled_labels.append(buf['labels'][i])
            return torch.stack(sampled_feats), torch.stack(sampled_labels)

        # Uniform replay over all buffered exemplars.
        all_feats  = torch.cat([v['features'] for v in self.buffer.values()], dim=0)
        all_labels = torch.cat([v['labels']   for v in self.buffer.values()], dim=0)
        n = all_feats.shape[0]

        if self.weighted_replay:
            # Importance-weighted replay.
            all_utils = torch.cat([v['utility'] for v in self.buffer.values()], dim=0)
            probs     = (all_utils + 1e-8) / (all_utils + 1e-8).sum()
            replace   = n < batch_size
            idx       = torch.multinomial(probs, min(batch_size, n), replacement=replace)
        else:
            idx = torch.randperm(n)[:min(batch_size, n)]

        return all_feats[idx], all_labels[idx]

    def get_prototypes(self) -> Dict[int, torch.Tensor]:
        """Return one mean feature vector per buffered class."""
        return {
            class_id: entry['features'].float().mean(dim=0)
            for class_id, entry in self.buffer.items()
        }

    @property
    def total_size(self) -> int:
        return sum(v['features'].shape[0] for v in self.buffer.values())

    def __repr__(self) -> str:
        classes = list(self.buffer.keys())
        mode = []
        if self.adaptive_kstar:  mode.append('AdaptK')
        if self.proj_geom:       mode.append('ProjGeom')
        if self.weighted_replay: mode.append('WtReplay')
        mode_str = '+'.join(mode) if mode else 'base'
        return (f"SGFRBuffer(strategy={self.strategy}, alpha={self.alpha}, "
                f"margin_weight={self.margin_weight}, boundary_ratio={self.boundary_ratio}, "
                f"mode={mode_str}, "
                f"balance={self.balance}, budget={self.budget_per_class}, "
                f"classes={len(classes)}, total={self.total_size})")
