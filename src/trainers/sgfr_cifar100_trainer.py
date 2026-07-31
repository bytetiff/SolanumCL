"""Seq-CIFAR-100 class-incremental trainer for SGFR."""

from __future__ import annotations

import sys
import time
import random as _rnd
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.cifar100_cil import (
    CIFAR100_ROOT,
    N_CLASSES,
    get_cifar100_tasks,
    make_cifar100_class_splits,
    make_cifar100_dense_label_map,
)
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.sgfr_buffer import SGFRBuffer
from src.models.convnext_model import expand_classifier_head
from src.models.frozen_backbone import build_torchvision_backbone
from src.trainers.fecam_leafnet_trainer import _load_backbone
from src.trainers.sgfr_leafnet_trainer import (
    DTYPE,
    _clone_classifier_state,
    _replay_only_calibrate_head,
    _restore_classifier_state,
    _train_task_with_replay,
)
from src.trainers.fecam_cifar100_trainer import _extract_features_c100
from src.protocol_fingerprint import attach_fingerprints
from src.margin_source import summarize_margin_sources
from src.utils.train_logger import TrainLogger

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

SUPPORTED_BACKBONES = ('convnext_tiny', 'resnet18', 'resnet34', 'resnet50', 'swin_t')


def _adaptive_head_alignment_steps(
    gap: float,
    gap_low: float,
    gap_high: float,
    max_steps: int,
) -> Tuple[int, float]:
    if gap_high <= gap_low:
        raise ValueError("head_alignment_gap_high must be greater than head_alignment_gap_low")
    if max_steps < 0:
        raise ValueError("head_alignment_steps must be non-negative")

    scale = (float(gap) - float(gap_low)) / (float(gap_high) - float(gap_low))
    scale = max(0.0, min(1.0, scale))
    return int(math.ceil(scale * int(max_steps))), scale


def _adaptive_head_alignment_lr(
    scale: float,
    lr_low: float,
    lr_high: float,
) -> float:
    if lr_low <= 0 or lr_high <= 0:
        raise ValueError("head alignment learning rates must be positive")
    if lr_high < lr_low:
        raise ValueError("head_alignment_lr_high must be greater than or equal to head_alignment_lr_low")

    scale = max(0.0, min(1.0, float(scale)))
    return float(lr_low + scale * (lr_high - lr_low))


def _validate_head_alignment_gap_source(source: str) -> str:
    if source not in ('test', 'train'):
        raise ValueError("head_alignment_gap_source must be one of: test, train")
    return source


def _backbone_feature_dim(backbone: str) -> int:
    dims = {
        'convnext_tiny': 768,
        'resnet18': 512,
        'resnet34': 512,
        'resnet50': 2048,
        'swin_t': 768,
    }
    try:
        return dims[backbone]
    except KeyError as exc:
        raise ValueError(
            f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}"
        ) from exc


def _load_sgfr_cifar100_backbone(backbone: str, device: str) -> object:
    if backbone == 'convnext_tiny':
        model = _load_backbone(device, imagenet_only=True)
        model.backbone_name = 'convnext_tiny'
        model.feature_dim = int(model.model.classifier.in_features)
        model.pretraining = 'imagenet1k'
        return model
    if backbone in ('resnet18', 'resnet34', 'resnet50', 'swin_t'):
        model = build_torchvision_backbone(
            backbone,
            num_classes=1,
            pretrained=True,
        )
        model = model.to(device)
        return model
    raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")


def _classifier_feature_dim(model: object) -> int:
    return int(model.model.classifier.in_features)


def make_sgfr_cifar100_protocol(
    *,
    budget: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
    replay_ratio: float,
    lambda_replay: float,
    k_star: int,
    strategy: str,
    device: str,
    n_tasks: int,
    backbone: str = 'convnext_tiny',
    class_order: str = 'sequential',
    class_order_seed: Optional[int] = None,
    replay_loss_scope: str,
    new_loss_scope: str,
    calibrate_diagonal: bool,
    calibration_steps: int,
    calibration_lr: float,
    post_task_head_alignment: bool = False,
    adaptive_head_alignment: bool = False,
    head_alignment_steps: int = 200,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment_lr: bool = False,
    head_alignment_lr_low: Optional[float] = None,
    head_alignment_lr_high: Optional[float] = None,
    head_alignment_gap_source: str = 'test',
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    margin_weight: float = 0.7,
    boundary_ratio: float = 0.2,
    margin_gate_gap_threshold: float = 20.0,
    margin_gate_gap_low: float = 10.0,
    margin_gate_gap_high: float = 35.0,
) -> dict:
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")
    if strategy == 'soft_gated_boundary_spectral' and margin_gate_gap_high <= margin_gate_gap_low:
        raise ValueError("margin_gate_gap_high must be greater than margin_gate_gap_low")
    if adaptive_head_alignment:
        post_task_head_alignment = True
    if post_task_head_alignment:
        _validate_head_alignment_gap_source(head_alignment_gap_source)
    if adaptive_head_alignment:
        _adaptive_head_alignment_steps(
            gap=head_alignment_gap_low,
            gap_low=head_alignment_gap_low,
            gap_high=head_alignment_gap_high,
            max_steps=head_alignment_steps,
        )
    if adaptive_head_alignment_lr and not adaptive_head_alignment:
        raise ValueError("adaptive_head_alignment_lr requires adaptive_head_alignment")
    resolved_head_alignment_lr = head_alignment_lr if head_alignment_lr is not None else calibration_lr
    resolved_lr_low = (
        head_alignment_lr_low if head_alignment_lr_low is not None else resolved_head_alignment_lr
    )
    resolved_lr_high = (
        head_alignment_lr_high if head_alignment_lr_high is not None else resolved_head_alignment_lr
    )
    if adaptive_head_alignment_lr:
        _adaptive_head_alignment_lr(0.0, resolved_lr_low, resolved_lr_high)
    normalized_order_seed = None if class_order == 'sequential' else (
        0 if class_order_seed is None else class_order_seed
    )
    task_raw_class_ids = make_cifar100_class_splits(
        n_tasks=n_tasks,
        total_classes=N_CLASSES,
        class_order=class_order,
        class_order_seed=normalized_order_seed,
    )
    dense_label_map = make_cifar100_dense_label_map(task_raw_class_ids)
    task_class_ids = [
        [dense_label_map[int(class_id)] for class_id in split]
        for split in task_raw_class_ids
    ]
    margin_score_type = (
        'abs_boundary_rank'
        if strategy in (
            'boundary_spectral',
            'gated_boundary_spectral',
            'soft_gated_boundary_spectral',
        )
        else 'low_margin_rank'
    )
    protocol = {
        'method': 'sgfr_cifar100',
        'dataset': 'cifar100',
        'task_order': (
            'sequential_fine_labels'
            if class_order == 'sequential'
            else f'shuffled_fine_labels_seed_{normalized_order_seed}'
        ),
        'class_order': class_order,
        'class_order_seed': normalized_order_seed,
        'n_tasks': n_tasks,
        'classes_per_task': len(task_class_ids[0]),
        'class_count_total': N_CLASSES,
        'task_class_ids': task_class_ids,
        'task_raw_class_ids': task_raw_class_ids,
        'label_mode': 'dense_by_task_order',
        'backbone': backbone,
        'pretraining': 'imagenet1k',
        'feature_dim': _backbone_feature_dim(backbone),
        'feature_extractor': 'frozen',
        'head': 'expanding_linear',
        'budget': budget,
        'budget_unit': 'per_class',
        'strategy': strategy,
        'replay_balance': 'task',
        'replay_loss_scope': replay_loss_scope,
        'new_loss_scope': new_loss_scope,
        'margin_score_scope': 'seen',
        'margin_score_type': margin_score_type,
        'margin_weight': margin_weight,
        'boundary_ratio': boundary_ratio,
        'calibrate_diagonal': calibrate_diagonal,
        'calibration_steps': calibration_steps,
        'calibration_lr': calibration_lr,
        'post_task_head_alignment': post_task_head_alignment,
        'adaptive_head_alignment': adaptive_head_alignment,
        'head_alignment_mode': (
            'adaptive_gap_lr'
            if adaptive_head_alignment and adaptive_head_alignment_lr
            else 'adaptive_gap'
            if adaptive_head_alignment
            else ('fixed' if post_task_head_alignment else 'none')
        ),
        'head_alignment_steps': head_alignment_steps,
        'head_alignment_lr': resolved_head_alignment_lr,
        'adaptive_head_alignment_lr': adaptive_head_alignment_lr,
        'head_alignment_lr_low': resolved_lr_low,
        'head_alignment_lr_high': resolved_lr_high,
        'head_alignment_gap_source': head_alignment_gap_source,
        'head_alignment_gap_low': head_alignment_gap_low,
        'head_alignment_gap_high': head_alignment_gap_high,
        'epochs': n_epochs,
        'batch_size': batch_size,
        'lr': lr,
        'k_star': k_star,
        'replay_ratio': replay_ratio,
        'lambda_replay': lambda_replay,
        'device': device,
    }
    if strategy == 'gated_boundary_spectral':
        protocol.update({
            'margin_gate_type': 'masked_global_gap',
            'margin_gate_gap_threshold': margin_gate_gap_threshold,
        })
    elif strategy == 'soft_gated_boundary_spectral':
        protocol.update({
            'margin_gate_type': 'soft_masked_global_gap',
            'margin_gate_gap_low': margin_gate_gap_low,
            'margin_gate_gap_high': margin_gate_gap_high,
        })
    return protocol

@torch.no_grad()
def _evaluate_sgfr_c100(
    model:      object,
    dataset,
    device:     str,
    batch_size: int = 128,
    use_autocast: bool = True,
) -> float:
    if len(dataset) == 0:
        return 0.0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    correct = total = 0
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                logits = model(imgs)
        else:
            eval_imgs = imgs if hasattr(model, 'extract_features') else imgs.to(DTYPE)
            logits = model(eval_imgs)
        preds    = logits.argmax(dim=1).cpu()
        correct += (preds == lbls).sum().item()
        total   += len(lbls)
    return 100.0 * correct / total if total > 0 else 0.0


@torch.no_grad()
def _evaluate_sgfr_c100_masked(
    model:      object,
    dataset,
    device:     str,
    allowed_class_ids: List[int],
    batch_size: int = 128,
    use_autocast: bool = True,
) -> float:
    if len(dataset) == 0 or not allowed_class_ids:
        return 0.0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    correct = total = 0
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        labels = lbls.to(device)
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                logits = model(imgs)
        else:
            eval_imgs = imgs if hasattr(model, 'extract_features') else imgs.to(DTYPE)
            logits = model(eval_imgs)
        mask = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
        mask[allowed_class_ids] = True
        masked_logits = logits.masked_fill(~mask.unsqueeze(0), float('-inf'))
        preds = masked_logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += len(labels)
    return 100.0 * correct / total if total > 0 else 0.0


@torch.no_grad()
def _evaluate_sgfr_c100_with_margins(
    model:      object,
    dataset,
    device:     str,
    batch_size: int = 128,
    use_autocast: bool = True,
) -> Tuple[float, float, float, List[float], List[int]]:
    if len(dataset) == 0:
        return 0.0, 0.0, 0.0, [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    correct = total = positive_margin = 0
    margins_all: List[float] = []
    rival_ids_all: List[int] = []
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        labels = lbls.to(device)
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                logits = model(imgs)
        else:
            eval_imgs = imgs if hasattr(model, 'extract_features') else imgs.to(DTYPE)
            logits = model(eval_imgs)
        logits_f = logits.float()
        preds = logits_f.argmax(dim=1)
        true_logits = logits_f.gather(1, labels.view(-1, 1)).squeeze(1)
        rival_logits = logits_f.clone()
        rival_logits.scatter_(1, labels.view(-1, 1), float('-inf'))
        rival_best = rival_logits.max(dim=1)
        rival_ids_all.extend(rival_best.indices.detach().cpu().tolist())
        margins = true_logits - rival_best.values
        margins_all.extend(margins.detach().cpu().tolist())
        positive_margin += (margins > 0).sum().item()
        correct += (preds == labels).sum().item()
        total += len(labels)
    if total <= 0:
        return 0.0, 0.0, 0.0, [], []
    return (
        100.0 * correct / total,
        sum(margins_all) / len(margins_all) if margins_all else 0.0,
        100.0 * positive_margin / total,
        margins_all,
        rival_ids_all,
    )


@torch.no_grad()
def _evaluate_head_features_for_gap(
    model: object,
    features: torch.Tensor,
    labels: torch.Tensor,
    allowed_class_ids: List[int],
    device: str,
    batch_size: int = 128,
    use_autocast: bool = True,
) -> Tuple[float, float]:
    if features.shape[0] == 0 or labels.shape[0] == 0:
        return 0.0, 0.0

    was_training = model.training
    model.eval()
    correct = masked_correct = total = 0
    try:
        for start in range(0, features.shape[0], batch_size):
            end = min(start + batch_size, features.shape[0])
            feats_b = features[start:end].to(device)
            labels_b = labels[start:end].to(device)

            if device == 'xpu' and use_autocast:
                with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                    logits = model.model.classifier(feats_b)
            else:
                logits = model.model.classifier(feats_b.float())

            logits_f = logits.float()
            preds = logits_f.argmax(dim=1)
            correct += (preds == labels_b).sum().item()

            mask = torch.zeros(logits_f.size(1), dtype=torch.bool, device=logits_f.device)
            valid_allowed = [
                class_id
                for class_id in allowed_class_ids
                if 0 <= class_id < logits_f.size(1)
            ]
            mask[valid_allowed] = True
            masked_logits = logits_f.masked_fill(~mask.unsqueeze(0), float('-inf'))
            masked_preds = masked_logits.argmax(dim=1)
            masked_correct += (masked_preds == labels_b).sum().item()
            total += labels_b.numel()
    finally:
        model.train(was_training)

    if total <= 0:
        return 0.0, 0.0
    return 100.0 * correct / total, 100.0 * masked_correct / total


def _summarize_margin_boundary_crossing(
    before_margins: List[float],
    after_margins: List[float],
) -> Dict[str, float]:
    n_compare = min(len(before_margins), len(after_margins))
    if n_compare <= 0:
        return {}

    before = before_margins[:n_compare]
    after = after_margins[:n_compare]
    neg_to_pos = sum(1 for b, a in zip(before, after) if b < 0.0 and a > 0.0)
    pos_to_neg = sum(1 for b, a in zip(before, after) if b > 0.0 and a < 0.0)
    pos_to_pos = sum(1 for b, a in zip(before, after) if b > 0.0 and a > 0.0)
    neg_to_neg = sum(1 for b, a in zip(before, after) if b < 0.0 and a < 0.0)
    before_positive = sum(1 for b in before if b > 0.0)
    after_positive = sum(1 for a in after if a > 0.0)
    mean_gain = sum(a - b for b, a in zip(before, after)) / n_compare

    return {
        'n': float(n_compare),
        'neg_to_pos': round(100.0 * neg_to_pos / n_compare, 3),
        'pos_to_neg': round(100.0 * pos_to_neg / n_compare, 3),
        'pos_to_pos': round(100.0 * pos_to_pos / n_compare, 3),
        'neg_to_neg': round(100.0 * neg_to_neg / n_compare, 3),
        'before_positive': round(100.0 * before_positive / n_compare, 3),
        'after_positive': round(100.0 * after_positive / n_compare, 3),
        'net_crossing': round(100.0 * (neg_to_pos - pos_to_neg) / n_compare, 3),
        'positive_rate_gain': round(
            100.0 * (after_positive - before_positive) / n_compare,
            3,
        ),
        'mean_margin_gain': round(mean_gain, 5),
    }


def _rank_margin_priority(margins: torch.Tensor) -> torch.Tensor:
    """Return high scores for the smallest global margins."""
    margins = margins.float().cpu()
    n = margins.numel()
    if n <= 0:
        return margins
    if n == 1:
        return torch.ones_like(margins)
    order = torch.argsort(margins, descending=False)
    ranks = torch.empty(n, dtype=torch.float32)
    ranks[order] = torch.arange(n, dtype=torch.float32)
    return 1.0 - ranks / float(n - 1)


def _rank_boundary_priority(margins: torch.Tensor) -> torch.Tensor:
    """Return high scores for margins closest to the decision boundary."""
    return _rank_margin_priority(margins.abs())


@torch.no_grad()
def _compute_global_margin_selection_scores_c100(
    model: object,
    features: torch.Tensor,
    labels: torch.Tensor,
    seen_class_ids: List[int],
    device: str,
    batch_size: int,
    score_type: str = 'low_margin_rank',
    use_autocast: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Score train features by low strict Class-IL margin over seen classes."""
    if features.shape[0] == 0:
        empty = torch.empty(0, dtype=torch.float32)
        return empty, empty
    if not seen_class_ids:
        return torch.ones(features.shape[0]), torch.zeros(features.shape[0])

    was_training = model.training
    model.eval()
    margins: List[torch.Tensor] = []
    seen_mask = None
    try:
        for start in range(0, features.shape[0], batch_size):
            end = min(start + batch_size, features.shape[0])
            feats_b = features[start:end].to(device)
            labels_b = labels[start:end].to(device)

            if device == 'xpu' and use_autocast:
                with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                    logits = model.model.classifier(feats_b)
            else:
                logits = model.model.classifier(feats_b.float())

            logits_f = logits.float()
            if seen_mask is None or seen_mask.numel() != logits_f.shape[1]:
                seen_mask = torch.zeros(
                    logits_f.shape[1],
                    dtype=torch.bool,
                    device=logits_f.device,
                )
                valid_seen = [
                    class_id
                    for class_id in seen_class_ids
                    if 0 <= class_id < logits_f.shape[1]
                ]
                seen_mask[valid_seen] = True

            masked_logits = logits_f.masked_fill(~seen_mask.unsqueeze(0), float('-inf'))
            true_logits = masked_logits.gather(1, labels_b.view(-1, 1)).squeeze(1)
            rival_logits = masked_logits.clone()
            rival_logits.scatter_(1, labels_b.view(-1, 1), float('-inf'))
            margins.append((true_logits - rival_logits.max(dim=1).values).detach().cpu())
    finally:
        model.train(was_training)

    margin_tensor = torch.cat(margins) if margins else torch.empty(0, dtype=torch.float32)
    if score_type == 'low_margin_rank':
        return _rank_margin_priority(margin_tensor), margin_tensor
    if score_type == 'abs_boundary_rank':
        return _rank_boundary_priority(margin_tensor), margin_tensor
    raise ValueError(f"Unsupported margin selection score_type: {score_type}")


def _measure_replay_calibrated_diagonal_c100(
    model:              object,
    buffer:             SGFRBuffer,
    dataset,
    seen_class_ids:     List[int],
    all_task_class_ids: List[List[int]],
    steps:              int,
    batch_size:         int,
    lr:                 float,
    replay_loss_scope:  str,
    device:             str,
    use_autocast:       bool = True,
) -> Tuple[float, List[float], float, float, List[int]]:
    if steps <= 0 or len(dataset) == 0:
        return _evaluate_sgfr_c100_with_margins(
            model,
            dataset,
            device,
            batch_size,
            use_autocast,
        )

    was_training = model.training
    head_state = _clone_classifier_state(model)
    try:
        _replay_only_calibrate_head(
            model=model,
            buffer=buffer,
            seen_class_ids=seen_class_ids,
            all_task_class_ids=all_task_class_ids,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            replay_loss_scope=replay_loss_scope,
            device=device,
            use_autocast=use_autocast,
        )
        return _evaluate_sgfr_c100_with_margins(
            model,
            dataset,
            device,
            batch_size,
            use_autocast,
        )
    finally:
        _restore_classifier_state(model, head_state)
        model.train(was_training)


def run_sgfr_cifar100(
    run_id:        int   = 1,
    seed:          int   = 42,
    budget:        int   = 50,
    n_epochs:      int   = 20,
    batch_size:    int   = 64,
    lr:            float = 3e-4,
    replay_ratio:  float = 0.3,
    lambda_replay: float = 2.0,
    k_star:        int   = 5,
    strategy:      str   = 'spectral_weighted',
    device:        str   = 'xpu',
    n_tasks:       int   = 10,
    backbone:      str   = 'convnext_tiny',
    class_order: str = 'sequential',
    class_order_seed: Optional[int] = None,
    replay_loss_scope: str = 'old',
    new_loss_scope: str = 'task',
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    adaptive_head_alignment: bool = False,
    head_alignment_steps: int = 200,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment_lr: bool = False,
    head_alignment_lr_low: Optional[float] = None,
    head_alignment_lr_high: Optional[float] = None,
    head_alignment_gap_source: str = 'test',
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    margin_weight: float = 0.7,
    boundary_ratio: float = 0.2,
    margin_gate_gap_threshold: float = 20.0,
    margin_gate_gap_low: float = 10.0,
    margin_gate_gap_high: float = 35.0,
    tasks_override: Optional[List[Dict]] = None,
    protocol_config_override: Optional[dict] = None,
    method_name: str = 'sgfr_cifar100',
    dataset_name: str = 'cifar100',
    save_dir:      Optional[Path] = None,
    logger:        Optional[TrainLogger] = None,
) -> dict:
    if logger is None:
        logger = TrainLogger("normal")
    if replay_loss_scope not in ('task', 'old', 'seen'):
        raise ValueError("replay_loss_scope must be one of: task, old, seen")
    if new_loss_scope not in ('task', 'seen'):
        raise ValueError("new_loss_scope must be one of: task, seen")
    if class_order not in ('sequential', 'shuffled'):
        raise ValueError("class_order must be one of: sequential, shuffled")
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")
    normalized_order_seed = None if class_order == 'sequential' else (
        0 if class_order_seed is None else class_order_seed
    )
    if calibration_lr is None:
        calibration_lr = lr
    if head_alignment_lr is None:
        head_alignment_lr = calibration_lr
    if head_alignment_lr_low is None:
        head_alignment_lr_low = head_alignment_lr
    if head_alignment_lr_high is None:
        head_alignment_lr_high = head_alignment_lr
    if adaptive_head_alignment:
        post_task_head_alignment = True
    if post_task_head_alignment:
        _validate_head_alignment_gap_source(head_alignment_gap_source)
    if adaptive_head_alignment:
        _adaptive_head_alignment_steps(
            gap=head_alignment_gap_low,
            gap_low=head_alignment_gap_low,
            gap_high=head_alignment_gap_high,
            max_steps=head_alignment_steps,
        )
    if adaptive_head_alignment_lr and not adaptive_head_alignment:
        raise ValueError("adaptive_head_alignment_lr requires adaptive_head_alignment")
    if adaptive_head_alignment_lr:
        _adaptive_head_alignment_lr(0.0, head_alignment_lr_low, head_alignment_lr_high)
    if protocol_config_override is None:
        protocol_config = make_sgfr_cifar100_protocol(
            budget=budget,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            replay_ratio=replay_ratio,
            lambda_replay=lambda_replay,
            k_star=k_star,
            strategy=strategy,
            device=device,
            n_tasks=n_tasks,
            backbone=backbone,
            class_order=class_order,
            class_order_seed=normalized_order_seed,
            replay_loss_scope=replay_loss_scope,
            new_loss_scope=new_loss_scope,
            calibrate_diagonal=calibrate_diagonal,
            calibration_steps=calibration_steps,
            calibration_lr=calibration_lr,
            post_task_head_alignment=post_task_head_alignment,
            adaptive_head_alignment=adaptive_head_alignment,
            head_alignment_steps=head_alignment_steps,
            head_alignment_lr=head_alignment_lr,
            adaptive_head_alignment_lr=adaptive_head_alignment_lr,
            head_alignment_lr_low=head_alignment_lr_low,
            head_alignment_lr_high=head_alignment_lr_high,
            head_alignment_gap_source=head_alignment_gap_source,
            head_alignment_gap_low=head_alignment_gap_low,
            head_alignment_gap_high=head_alignment_gap_high,
            margin_weight=margin_weight,
            boundary_ratio=boundary_ratio,
            margin_gate_gap_threshold=margin_gate_gap_threshold,
            margin_gate_gap_low=margin_gate_gap_low,
            margin_gate_gap_high=margin_gate_gap_high,
        )
    else:
        protocol_config = dict(protocol_config_override)
    protocol_fields = attach_fingerprints(
        protocol_config,
        run_id=run_id,
        seed=seed,
    )

    _rnd.seed(seed)
    torch.manual_seed(seed)

    t_start = time.time()
    if tasks_override is None:
        tasks = get_cifar100_tasks(
            CIFAR100_ROOT,
            n_tasks=n_tasks,
            class_order=class_order,
            class_order_seed=normalized_order_seed,
            label_mode='dense',
        )
    else:
        tasks = tasks_override
    le      = IncrementalLabelEncoder(normalize=False)
    model   = _load_sgfr_cifar100_backbone(backbone, device)
    feature_dim = _classifier_feature_dim(model)
    buffer  = SGFRBuffer(
        budget_per_class=budget,
        strategy=strategy,
        balance='task',
        margin_weight=margin_weight,
        boundary_ratio=boundary_ratio,
    )

    T  = len(tasks)
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    all_test_ds: Dict[int, object] = {}
    task_names:  List[str]         = []
    plasticity:  Dict[str, float]  = {}
    task_times:  Dict[str, float]  = {}
    task_class_ids_seen: List[List[int]] = []
    task_masked_diagonal: Dict[str, float] = {}
    global_diagonal_gap: Dict[str, float] = {}
    calibrated_diagonal: Dict[str, float] = {}
    calibrated_diagonal_gain: Dict[str, float] = {}
    calibrated_margin_crossing: Dict[str, Dict[str, float]] = {}
    calibrated_margin_gain: Dict[str, float] = {}
    calibrated_margin_mean: Dict[str, float] = {}
    calibrated_positive_margin_rate: Dict[str, float] = {}
    head_alignment: Dict[str, Dict[str, float | int | str]] = {}
    pre_alignment_diagonal: Dict[str, float] = {}
    pre_alignment_masked_diagonal: Dict[str, float] = {}
    pre_alignment_gap: Dict[str, float] = {}
    margin_mean: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    margin_positive_rate: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    margin_source_matrix: List[List[Optional[dict]]] = [[None] * T for _ in range(T)]
    diagonal_margin_vectors: Dict[int, List[float]] = {}
    first_replay_margin_crossing: Dict[str, float] = {}
    first_replay_margin_gain: Dict[str, float] = {}
    margin_gate: Dict[str, Dict[str, float | bool | str]] = {}

    for j, task in enumerate(tasks):
        t_task = time.time()
        name   = f'task_{j:02d}'
        task_names.append(name)
        all_test_ds[j] = task['test_ds']

        le.fit_new(task['class_names'])
        n_new = len(task['class_ids'])
        task_class_ids = list(task['class_ids'])
        task_raw_class_ids = list(task.get('raw_class_ids', task_class_ids))
        task_class_ids_seen.append(task_class_ids)
        seen_class_ids = [
            class_id
            for class_ids in task_class_ids_seen
            for class_id in class_ids
        ]

        if j == 0:
            # Rebuild the initial pretrained head for task 0.
            model.model.classifier = torch.nn.Linear(feature_dim, n_new).to(device)
            torch.nn.init.xavier_uniform_(model.model.classifier.weight, gain=0.1)
            torch.nn.init.zeros_(model.model.classifier.bias)
        else:
            expand_classifier_head(model, n_new)

        logger.task_start(
            j + 1,
            T,
            name,
            classes=task_class_ids,
            total_classes=le.num_classes,
        )
        if task_raw_class_ids != task_class_ids:
            logger.row("raw-classes", [",".join(str(cid) for cid in task_raw_class_ids)])
        logger.row("train", [f"{n_epochs} epochs", f"buffer={buffer.total_size}"])

        feats, lbls = _extract_features_c100(model, task['train_ds'], device, batch_size)

        _train_task_with_replay(
            model          = model,
            task_feats     = feats,
            task_labels    = lbls,
            task_class_ids = task_class_ids,
            seen_class_ids = seen_class_ids,
            all_task_class_ids = task_class_ids_seen,
            buffer         = buffer,
            n_epochs       = n_epochs,
            batch_size     = batch_size,
            lr             = lr,
            replay_ratio   = replay_ratio,
            lambda_replay  = lambda_replay,
            replay_loss_scope = replay_loss_scope,
            new_loss_scope = new_loss_scope,
            device         = device,
        )

        selection_scores = None
        margin_selection_mean: Optional[float] = None
        effective_boundary_ratio: Optional[float] = None
        if strategy in ('gated_boundary_spectral', 'soft_gated_boundary_spectral'):
            gate_acc, _gate_margin, _gate_pos, _gate_margins, _gate_rivals = (
                _evaluate_sgfr_c100_with_margins(
                    model,
                    task['test_ds'],
                    device,
                    batch_size,
                )
            )
            gate_masked = _evaluate_sgfr_c100_masked(
                model,
                task['test_ds'],
                device,
                task_class_ids,
                batch_size,
            )
            gate_gap = gate_masked - gate_acc
            if strategy == 'gated_boundary_spectral':
                gate_scale = 1.0 if gate_gap >= margin_gate_gap_threshold else 0.0
                effective_boundary_ratio = boundary_ratio * gate_scale
                gate_active = gate_scale > 0.0
                margin_gate[name] = {
                    'type': 'masked_global_gap',
                    'active': bool(gate_active),
                    'gap': round(gate_gap, 3),
                    'threshold': round(float(margin_gate_gap_threshold), 3),
                    'diag_acc': round(gate_acc, 3),
                    'masked_acc': round(gate_masked, 3),
                    'gate_scale': round(float(gate_scale), 3),
                    'effective_boundary_ratio': round(float(effective_boundary_ratio), 3),
                }
                logger.row(
                    "gate",
                    [
                        f"active={'yes' if gate_active else 'no'}",
                        f"gap={gate_gap:.2f} pp",
                        f"threshold={margin_gate_gap_threshold:.2f} pp",
                        f"boundary_ratio={effective_boundary_ratio:.2f}",
                    ],
                )
            else:
                gate_scale = (gate_gap - margin_gate_gap_low) / (
                    margin_gate_gap_high - margin_gate_gap_low
                )
                gate_scale = max(0.0, min(1.0, gate_scale))
                effective_boundary_ratio = boundary_ratio * gate_scale
                gate_active = gate_scale > 0.0
                margin_gate[name] = {
                    'type': 'soft_masked_global_gap',
                    'active': bool(gate_active),
                    'gap': round(gate_gap, 3),
                    'gap_low': round(float(margin_gate_gap_low), 3),
                    'gap_high': round(float(margin_gate_gap_high), 3),
                    'diag_acc': round(gate_acc, 3),
                    'masked_acc': round(gate_masked, 3),
                    'gate_scale': round(float(gate_scale), 3),
                    'effective_boundary_ratio': round(float(effective_boundary_ratio), 3),
                }
                logger.row(
                    "gate",
                    [
                        f"active={'yes' if gate_active else 'no'}",
                        f"gap={gate_gap:.2f} pp",
                        f"range={margin_gate_gap_low:.2f}..{margin_gate_gap_high:.2f} pp",
                        f"scale={gate_scale:.2f}",
                        f"boundary_ratio={effective_boundary_ratio:.2f}",
                    ],
                )

        if strategy in (
            'global_margin',
            'spectral_margin',
            'boundary_spectral',
            'gated_boundary_spectral',
            'soft_gated_boundary_spectral',
        ):
            score_type = (
                'abs_boundary_rank'
                if strategy in (
                    'boundary_spectral',
                    'gated_boundary_spectral',
                    'soft_gated_boundary_spectral',
                )
                else 'low_margin_rank'
            )
            should_compute_scores = (
                strategy not in (
                    'gated_boundary_spectral',
                    'soft_gated_boundary_spectral',
                )
                or (effective_boundary_ratio is not None and effective_boundary_ratio > 0.0)
            )
            if should_compute_scores:
                selection_scores, selection_margins = _compute_global_margin_selection_scores_c100(
                    model=model,
                    features=feats,
                    labels=lbls,
                    seen_class_ids=seen_class_ids,
                    device=device,
                    batch_size=batch_size,
                    score_type=score_type,
                )
            else:
                selection_margins = torch.empty(0, dtype=torch.float32)
            if selection_margins.numel() > 0:
                margin_selection_mean = float(selection_margins.mean().item())
                margin_selection_abs_mean = float(selection_margins.abs().mean().item())
            else:
                margin_selection_abs_mean = 0.0
            if strategy in (
                'boundary_spectral',
                'gated_boundary_spectral',
                'soft_gated_boundary_spectral',
            ):
                if strategy == 'gated_boundary_spectral':
                    score_label = "boundary-gated"
                elif strategy == 'soft_gated_boundary_spectral':
                    score_label = "boundary-soft-gated"
                else:
                    score_label = "boundary"
                logger.row(
                    "select",
                    [
                        f"score={score_label}",
                        "scope=seen",
                        f"boundary_ratio={(effective_boundary_ratio if effective_boundary_ratio is not None else boundary_ratio):.2f}",
                        f"mean_abs_margin={margin_selection_abs_mean:.4f}",
                    ],
                )
            else:
                logger.row(
                    "select",
                    [
                        "score=global_margin",
                        "scope=seen",
                        f"beta={margin_weight:.2f}",
                        f"mean_margin={margin_selection_mean or 0.0:.4f}",
                    ],
                )

        # Store replay features after training to preserve the CIL protocol.
        for class_id in task_class_ids:
            mask = (lbls == class_id)
            if mask.sum() < 2:
                continue
            buffer.build_and_store(
                class_id = class_id,
                features = feats[mask],
                labels   = lbls[mask],
                k_star   = k_star,
                budget   = budget,
                task_idx = j,
                selection_scores = selection_scores[mask] if selection_scores is not None else None,
                effective_boundary_ratio = effective_boundary_ratio,
            )

        if post_task_head_alignment:
            if head_alignment_gap_source == 'test':
                pre_acc, _pre_mean_margin, _pre_pos_margin, _pre_margins, _pre_rivals = (
                    _evaluate_sgfr_c100_with_margins(
                        model,
                        task['test_ds'],
                        device,
                        batch_size,
                    )
                )
                pre_masked = _evaluate_sgfr_c100_masked(
                    model,
                    task['test_ds'],
                    device,
                    task_class_ids,
                    batch_size,
                )
            else:
                pre_acc, pre_masked = _evaluate_head_features_for_gap(
                    model=model,
                    features=feats,
                    labels=lbls,
                    allowed_class_ids=task_class_ids,
                    device=device,
                    batch_size=batch_size,
                )
            pre_gap = pre_masked - pre_acc
            pre_alignment_diagonal[name] = round(pre_acc, 3)
            pre_alignment_masked_diagonal[name] = round(pre_masked, 3)
            pre_alignment_gap[name] = round(pre_gap, 3)

            if adaptive_head_alignment:
                effective_steps, gate_scale = _adaptive_head_alignment_steps(
                    gap=pre_gap,
                    gap_low=head_alignment_gap_low,
                    gap_high=head_alignment_gap_high,
                    max_steps=head_alignment_steps,
                )
                effective_lr = (
                    _adaptive_head_alignment_lr(
                        gate_scale,
                        float(head_alignment_lr_low),
                        float(head_alignment_lr_high),
                    )
                    if adaptive_head_alignment_lr
                    else float(head_alignment_lr)
                )
                alignment_mode = 'adaptive_gap_lr' if adaptive_head_alignment_lr else 'adaptive_gap'
            else:
                effective_steps = int(head_alignment_steps)
                gate_scale = 1.0
                effective_lr = float(head_alignment_lr)
                alignment_mode = 'fixed'

            align_t0 = time.time()
            if effective_steps > 0:
                _replay_only_calibrate_head(
                    model=model,
                    buffer=buffer,
                    seen_class_ids=seen_class_ids,
                    all_task_class_ids=task_class_ids_seen,
                    steps=effective_steps,
                    batch_size=batch_size,
                    lr=effective_lr,
                    replay_loss_scope=replay_loss_scope,
                    device=device,
                )
            elapsed_alignment = time.time() - align_t0
            head_alignment[name] = {
                'type': 'post_task_replay_only_head_alignment',
                'mode': alignment_mode,
                'steps': int(effective_steps),
                'requested_max_steps': int(head_alignment_steps),
                'effective_steps': int(effective_steps),
                'lr': float(effective_lr),
                'base_lr': float(head_alignment_lr),
                'adaptive_lr': bool(adaptive_head_alignment_lr),
                'lr_low': round(float(head_alignment_lr_low), 8),
                'lr_high': round(float(head_alignment_lr_high), 8),
                'replay_loss_scope': replay_loss_scope,
                'gate_scale': round(float(gate_scale), 5),
                'gap': round(pre_gap, 3),
                'gap_source': head_alignment_gap_source,
                'gap_low': round(float(head_alignment_gap_low), 3),
                'gap_high': round(float(head_alignment_gap_high), 3),
                'pre_diagonal': round(pre_acc, 3),
                'pre_masked_diagonal': round(pre_masked, 3),
                'elapsed_s': round(elapsed_alignment, 3),
            }
            if adaptive_head_alignment:
                logger.row(
                    "head-align",
                    [
                        "mode=adaptive",
                        f"steps={effective_steps}/{head_alignment_steps}",
                        f"source={head_alignment_gap_source}",
                        f"gap={pre_gap:.2f} pp",
                        f"scale={gate_scale:.2f}",
                        f"lr={effective_lr:g}",
                        (
                            f"lr_range={head_alignment_lr_low:g}..{head_alignment_lr_high:g}"
                            if adaptive_head_alignment_lr
                            else "lr_mode=fixed"
                        ),
                    ],
                )
            else:
                logger.row(
                    "head-align",
                    [
                        "mode=fixed",
                        f"steps={effective_steps}",
                        f"source={head_alignment_gap_source}",
                        f"lr={effective_lr:g}",
                        f"scope={replay_loss_scope}",
                    ],
                )

        del feats, lbls

        for i in range(j + 1):
            acc_i, mean_margin, pos_margin, margins, rivals = _evaluate_sgfr_c100_with_margins(
                model, all_test_ds[i], device, batch_size
            )
            R[i][j] = round(acc_i, 3)
            margin_mean[i][j] = round(mean_margin, 5)
            margin_positive_rate[i][j] = round(pos_margin, 3)
            margin_source_matrix[i][j] = summarize_margin_sources(
                margins,
                rivals,
                eval_task_idx=i,
                all_task_class_ids=task_class_ids_seen,
            )
            should_log_eval = logger.enabled_for("verbose") or i == j or j == T - 1
            if should_log_eval:
                logger.row(
                    "eval",
                    [
                        f"R[{i},{j}]={acc_i:.2f}%",
                        f"task={task_names[i]}",
                        f"margin={mean_margin:.4f}",
                        f"pos={pos_margin:.2f}%",
                    ],
                )

            if i == j:
                plasticity[name] = round(acc_i, 3)
                diagonal_margin_vectors[i] = margins
            elif i == j - 1 and i in diagonal_margin_vectors:
                prev_margins = diagonal_margin_vectors[i]
                n_compare = min(len(prev_margins), len(margins))
                if n_compare > 0:
                    crossed = sum(
                        1 for before, after in zip(prev_margins[:n_compare], margins[:n_compare])
                        if before < 0.0 and after > 0.0
                    )
                    crossing = 100.0 * crossed / n_compare
                    first_replay_margin_crossing[task_names[i]] = round(crossing, 3)
                    diag_margin = margin_mean[i][i]
                    if diag_margin is not None:
                        first_replay_margin_gain[task_names[i]] = round(
                            mean_margin - float(diag_margin), 5
                        )
                    logger.row(
                        "first-replay",
                        [
                            f"task={task_names[i]}",
                            f"cross={crossing:.2f}%",
                            f"margin_gain={first_replay_margin_gain.get(task_names[i], 0.0):.4f}",
                        ],
                    )

        logger.row("diagonal", [f"R[{j},{j}]={R[j][j]:.2f}%", f"buffer={buffer.total_size}"])

        diag_masked = _evaluate_sgfr_c100_masked(
            model, task['test_ds'], device, task_class_ids, batch_size
        )
        task_masked_diagonal[name] = round(diag_masked, 3)
        global_diagonal_gap[name] = round(diag_masked - R[j][j], 3)
        logger.row(
            "masked",
            [
                f"R_masked[{j},{j}]={diag_masked:.2f}%",
                f"gap={global_diagonal_gap[name]:.2f} pp",
            ],
        )

        if calibrate_diagonal:
            diag_cal, cal_mean_margin, cal_pos_margin, cal_margins, _cal_rivals = _measure_replay_calibrated_diagonal_c100(
                model=model,
                buffer=buffer,
                dataset=task['test_ds'],
                seen_class_ids=seen_class_ids,
                all_task_class_ids=task_class_ids_seen,
                steps=calibration_steps,
                batch_size=batch_size,
                lr=calibration_lr,
                replay_loss_scope=replay_loss_scope,
                device=device,
            )
            calibrated_diagonal[name] = round(diag_cal, 3)
            calibrated_diagonal_gain[name] = round(diag_cal - R[j][j], 3)
            calibrated_margin_mean[name] = round(cal_mean_margin, 5)
            calibrated_positive_margin_rate[name] = round(cal_pos_margin, 3)
            diag_mean_margin = margin_mean[j][j]
            if diag_mean_margin is not None:
                calibrated_margin_gain[name] = round(cal_mean_margin - float(diag_mean_margin), 5)
            calibrated_margin_crossing[name] = _summarize_margin_boundary_crossing(
                diagonal_margin_vectors.get(j, []),
                cal_margins,
            )
            logger.row(
                "rcal",
                [
                    f"R_cal[{j},{j}]={diag_cal:.2f}%",
                    f"gain={calibrated_diagonal_gain[name]:.2f} pp",
                ],
            )
            crossing = calibrated_margin_crossing.get(name, {})
            if crossing:
                logger.row(
                    "rcal-cross",
                    [
                        f"neg->pos={crossing['neg_to_pos']:.2f}%",
                        f"pos->neg={crossing['pos_to_neg']:.2f}%",
                        f"margin_gain={calibrated_margin_gain.get(name, 0.0):.4f}",
                    ],
                )

        task_times[name] = round(time.time() - t_task, 1)

    T_done   = len(task_names)
    accuracy = {task_names[i]: round(R[i][T_done-1], 3) for i in range(T_done)}
    avg_acc  = sum(accuracy.values()) / T_done

    bwt_vals = [R[i][T_done-1] - R[i][i]
                for i in range(T_done-1)
                if R[i][T_done-1] is not None and R[i][i] is not None]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    calibrated_bwt_per_task: Dict[str, float] = {}
    calibrated_bwt_vals = []
    for i in range(T_done - 1):
        task_name_i = task_names[i]
        r_cal = calibrated_diagonal.get(task_name_i)
        if r_cal is not None and R[i][T_done - 1] is not None:
            bwt_cal_i = R[i][T_done - 1] - r_cal
            calibrated_bwt_per_task[task_name_i] = round(bwt_cal_i, 3)
            calibrated_bwt_vals.append(bwt_cal_i)
    calibrated_bwt = (
        sum(calibrated_bwt_vals) / len(calibrated_bwt_vals)
        if calibrated_bwt_vals else None
    )

    forgetting: Dict[str, float] = {}
    for i in range(T_done-1):
        peak  = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done-1]
        forgetting[task_names[i]] = round(max(0.0, peak - final), 3)
    avg_fm = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0
    diagonal_margin_source = {
        task_names[i]: margin_source_matrix[i][i]
        for i in range(T_done)
        if margin_source_matrix[i][i] is not None
    }
    first_replay_margin_source = {
        task_names[i]: margin_source_matrix[i][i + 1]
        for i in range(T_done - 1)
        if margin_source_matrix[i][i + 1] is not None
    }

    elapsed = time.time() - t_start
    logger.run_done(
        elapsed,
        {
            "avg_acc": f"{avg_acc:.2f}%",
            "bwt": f"{bwt:+.2f}%",
            "fm": f"{avg_fm:.2f}%",
        },
    )

    return {
        'method':                 method_name,
        **protocol_fields,
        'run_id':                 run_id,
        'seed':                   seed,
        'dataset':                dataset_name,
        'n_tasks':                T_done,
        'backbone':               backbone,
        'pretraining':            getattr(model, 'pretraining', 'imagenet1k'),
        'feature_dim':            feature_dim,
        'class_order':            class_order,
        'class_order_seed':       normalized_order_seed,
        'budget':                 budget,
        'n_epochs':               n_epochs,
        'strategy':               strategy,
        'margin_weight':          margin_weight,
        'boundary_ratio':         boundary_ratio,
        'margin_gate_type': (
            'masked_global_gap'
            if strategy == 'gated_boundary_spectral'
            else 'soft_masked_global_gap'
            if strategy == 'soft_gated_boundary_spectral'
            else 'none'
        ),
        'margin_gate_gap_threshold': margin_gate_gap_threshold,
        'margin_gate_gap_low':    margin_gate_gap_low,
        'margin_gate_gap_high':   margin_gate_gap_high,
        'margin_gate':            margin_gate,
        'margin_score_scope':     'seen',
        'margin_score_type': (
            'abs_boundary_rank'
            if strategy in (
                'boundary_spectral',
                'gated_boundary_spectral',
                'soft_gated_boundary_spectral',
            )
            else 'low_margin_rank'
        ),
        'replay_loss_scope':      replay_loss_scope,
        'new_loss_scope':         new_loss_scope,
        'calibrate_diagonal':     calibrate_diagonal,
        'calibration_steps':      calibration_steps,
        'calibration_lr':         calibration_lr,
        'post_task_head_alignment': post_task_head_alignment,
        'adaptive_head_alignment': adaptive_head_alignment,
        'head_alignment_mode': (
            'adaptive_gap_lr'
            if adaptive_head_alignment and adaptive_head_alignment_lr
            else 'adaptive_gap'
            if adaptive_head_alignment
            else ('fixed' if post_task_head_alignment else 'none')
        ),
        'head_alignment_steps':   head_alignment_steps,
        'head_alignment_lr':      head_alignment_lr,
        'adaptive_head_alignment_lr': adaptive_head_alignment_lr,
        'head_alignment_lr_low':  head_alignment_lr_low,
        'head_alignment_lr_high': head_alignment_lr_high,
        'head_alignment_gap_source': head_alignment_gap_source,
        'head_alignment_gap_low': head_alignment_gap_low,
        'head_alignment_gap_high': head_alignment_gap_high,
        'head_alignment':         head_alignment,
        'device':                 device,
        'elapsed_s':              round(elapsed, 1),
        'accuracy':               accuracy,
        'avg_acc':                round(avg_acc, 5),
        'bwt':                    round(bwt, 3),
        'forgetting':             forgetting,
        'avg_forgetting':         round(avg_fm, 3),
        'plasticity_per_task':    plasticity,
        'task_masked_diagonal':   task_masked_diagonal,
        'global_diagonal_gap':    global_diagonal_gap,
        'pre_alignment_diagonal': pre_alignment_diagonal,
        'pre_alignment_masked_diagonal': pre_alignment_masked_diagonal,
        'pre_alignment_gap':      pre_alignment_gap,
        'calibrated_diagonal':    calibrated_diagonal,
        'calibrated_diagonal_gain': calibrated_diagonal_gain,
        'calibrated_margin_crossing': calibrated_margin_crossing,
        'calibrated_margin_gain': calibrated_margin_gain,
        'calibrated_margin_mean': calibrated_margin_mean,
        'calibrated_positive_margin_rate': calibrated_positive_margin_rate,
        'calibrated_bwt':         round(calibrated_bwt, 3) if calibrated_bwt is not None else None,
        'calibrated_bwt_per_task': calibrated_bwt_per_task,
        'mean_margin_matrix':     [[margin_mean[i][j] for j in range(T_done)] for i in range(T_done)],
        'positive_margin_rate_matrix': [
            [margin_positive_rate[i][j] for j in range(T_done)] for i in range(T_done)
        ],
        'margin_source_matrix': [
            [margin_source_matrix[i][j] for j in range(T_done)] for i in range(T_done)
        ],
        'diagonal_margin_source': diagonal_margin_source,
        'first_replay_margin_source': first_replay_margin_source,
        'first_replay_margin_crossing': first_replay_margin_crossing,
        'first_replay_margin_gain': first_replay_margin_gain,
        'training_time_per_task': task_times,
        'buffer_size':            buffer.total_size,
        'buffer_n_exemplars':     buffer.total_size,
        'num_classes':            sum(len(ids) for ids in task_class_ids_seen),
        'task_names':             task_names,
        'task_class_ids':         task_class_ids_seen,
        'task_raw_class_ids':     [
            list(task.get('raw_class_ids', task['class_ids']))
            for task in tasks[:T_done]
        ],
        'R_matrix':               R,
    }
