"""LeafNet class-incremental trainer for SGFR.

This module trains a frozen ConvNeXt feature extractor with an expanding linear
head and feature replay. Comments are intentionally limited to protocol details
that are easy to misread from the code alone.
"""

from __future__ import annotations

import sys
import time
import random as _rnd
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import TomatoConvNeXt, expand_classifier_head
from src.models.sgfr_buffer import SGFRBuffer, compute_budgets_proportional
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol
from src.margin_source import summarize_margin_sources

LEAFNET_ROOT = ROOT / 'src' / 'data' / 'raw' / 'leafnet'
CKPT_S1      = ROOT / 'checkpoints' / 'stage1_tomato_leafnet'
CKPT_CIL     = ROOT / 'checkpoints' / 'cil_leafnet'

DTYPE      = torch.bfloat16
_MEAN      = (0.485, 0.456, 0.406)
_STD       = (0.229, 0.224, 0.225)
IMG_SIZE   = 224
IMG_RESIZE = 256          # pre-crop resize
_SPLIT     = (0.80, 0.10)

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.1, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])
TEST_TF = transforms.Compose([
    transforms.Resize(IMG_RESIZE),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

LEAFNET_TASKS = [
    # (task_name, [class_prefixes])
    ('Potato',    ['Potato__']),
    ('Pepper',    ['Pepper__']),
    ('Apple',     ['Apple__']),
    ('Grape',     ['Grape__']),
    ('Cassava',   ['Cassava__']),
    ('Mango',     ['Mango__']),
    ('Cashew',    ['Cashew__']),
    ('Coffee',    ['Coffee__']),
    ('Tea',       ['Tea__']),
    ('OtherBig',  ['Orange__', 'Soybean__']),
    ('Other',     ['Black__', 'Cherry__', 'Cucumber__',
                   'Peach__', 'Raspberry__', 'Squash__', 'Strawberry__']),
    ('Maize',     ['Maize__']),
    ('Sugarcane', ['Sugarcane__']),
]

K_STAR_DEFAULT = 5


def make_sgfr_leafnet_protocol(
    *,
    budget: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
    replay_ratio: float,
    lambda_replay: float,
    device: str,
    psize: bool,
    k_star: int,
    cosine_head: bool,
    adaptive_kstar: bool,
    proj_geom: bool,
    weighted_replay: bool,
    alpha: float,
    spectral_proj: bool,
    imagenet_only: bool,
    strategy: str,
    replay_balance: str,
    spectral_head: bool,
    adaptive_epochs: bool,
    target_steps: int,
    replay_loss_scope: str,
    new_loss_scope: str,
    calibrate_diagonal: bool,
    calibration_steps: int,
    calibration_lr: float,
) -> dict:
    return {
        'method': 'sgfr_leafnet',
        'dataset': 'leafnet',
        'task_order': ['Tomato'] + [name for name, _ in LEAFNET_TASKS],
        'n_tasks': len(LEAFNET_TASKS) + 1,
        'backbone': 'convnext_tiny',
        'pretraining': 'imagenet1k' if imagenet_only else 'stage1_tomato_leafnet',
        'feature_extractor': 'frozen',
        'head': 'expanding_linear',
        'budget': budget,
        'budget_mode': 'psize' if psize else 'uniform',
        'budget_unit': 'per_class',
        'strategy': strategy,
        'replay_balance': replay_balance,
        'replay_loss_scope': replay_loss_scope,
        'new_loss_scope': new_loss_scope,
        'calibrate_diagonal': calibrate_diagonal,
        'calibration_steps': calibration_steps,
        'calibration_lr': calibration_lr,
        'epochs': n_epochs,
        'adaptive_epochs': adaptive_epochs,
        'target_steps': target_steps,
        'batch_size': batch_size,
        'lr': lr,
        'k_star': k_star,
        'replay_ratio': replay_ratio,
        'lambda_replay': lambda_replay,
        'device': device,
        'cosine_head': cosine_head,
        'adaptive_kstar': adaptive_kstar,
        'proj_geom': proj_geom,
        'weighted_replay': weighted_replay,
        'alpha': alpha,
        'spectral_proj': spectral_proj,
        'spectral_head': spectral_head,
    }

class _FlatDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label


def _scan_leafnet_prefix(
    root: Path,
    prefixes: List[str],
) -> List[Tuple[str, str]]:
    samples: Dict[str, Tuple[str, str]] = {}
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        if not any(cls_dir.name.startswith(p) for p in prefixes):
            continue
        for img_path in cls_dir.rglob('*'):
            if img_path.suffix in _IMG_EXTS:
                key = str(img_path).lower()
                if key not in samples:
                    samples[key] = (str(img_path), cls_dir.name)
    return list(samples.values())


def _assign_labels(
    samples: List[Tuple[str, str]],
    le: IncrementalLabelEncoder,
) -> List[Tuple[str, int]]:
    return [(path, le.transform(cls)) for path, cls in samples]


def _stratified_split(
    samples: List[Tuple[str, int]],
    train_ratio: float = _SPLIT[0],
    val_ratio: float = _SPLIT[1],
    seed: int = 42,
) -> Tuple[List, List, List]:
    rng = _rnd.Random(seed)
    by_class: Dict[int, List] = defaultdict(list)
    for item in samples:
        by_class[item[1]].append(item)

    train, val, test = [], [], []
    for cls_samples in by_class.values():
        cls_copy = cls_samples[:]
        rng.shuffle(cls_copy)
        n = len(cls_copy)
        n_train = max(1, int(n * train_ratio))
        n_val   = max(1, int(n * val_ratio))
        train.extend(cls_copy[:n_train])
        val.extend(cls_copy[n_train:n_train + n_val])
        test.extend(cls_copy[n_train + n_val:])
    return train, val, test


def _load_base_model(
    device: str,
    n_tomato_classes: int,
    cosine_head: bool = False,
    imagenet_only: bool = False,
    spectral_head: bool = False,
    spectral_k_star: int = 5,
) -> TomatoConvNeXt:
    if imagenet_only:
        print(f'[ImageNet] Loading pretrained ConvNeXt-Tiny (no Stage-1, no plant fine-tuning)...')
        model = TomatoConvNeXt(
            num_classes=n_tomato_classes, pretrained=True, cosine_head=cosine_head,
            spectral_head=spectral_head, spectral_k_star=spectral_k_star,
        )
        model = model.to(device)
        model.model.convnext.requires_grad_(False)
        print(f'[OK] ImageNet backbone frozen ({n_tomato_classes} head classes, head weights random)')
        return model

    ckpt_candidates = list(CKPT_S1.glob('*_best.pth'))
    if not ckpt_candidates:
        ckpt_candidates = list(CKPT_S1.glob('*.pth'))
    if not ckpt_candidates:
        raise FileNotFoundError(
            f'Stage-1 checkpoint not found in {CKPT_S1}. '
            f'Run: python scripts/train/train_stage1.py '
            f'--config configs/stage1_tomato_leafnet.yaml'
        )
    ckpt_path = sorted(ckpt_candidates)[-1]
    print(f'[Stage-1] Loading checkpoint: {ckpt_path}')

    model = TomatoConvNeXt(
        num_classes=n_tomato_classes, pretrained=False, cosine_head=cosine_head,
        spectral_head=spectral_head, spectral_k_star=spectral_k_star,
    )
    ckpt  = torch.load(str(ckpt_path), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)

    model_state = model.state_dict()
    filtered = {
        k: v for k, v in state.items()
        if k in model_state and v.shape == model_state[k].shape
    }
    model.load_state_dict(filtered, strict=False)
    model = model.to(device)

    model.model.convnext.requires_grad_(False)
    print(f'[OK] Stage-1 backbone loaded + frozen ({len(filtered)} tensors matched)')
    return model


@torch.no_grad()
def extract_features(
    model:         TomatoConvNeXt,
    samples:       List[Tuple[str, int]],
    device:        str,
    batch_size:    int = 32,
    use_autocast:  bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    feat_list: List[torch.Tensor] = []

    def _hook(module: nn.Module, inp, out):
        feat_list.append(inp[0].detach().float().cpu())

    handle = model.model.classifier.register_forward_hook(_hook)
    loader = DataLoader(
        _FlatDataset(samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    labels_list: List[int] = []

    for imgs, labels in loader:
        imgs_dev = imgs.to(device)
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                _ = model(imgs_dev)
        else:
            _ = model(imgs_dev.to(DTYPE))
        labels_list.extend(labels.tolist())

    handle.remove()
    return (
        torch.cat(feat_list, dim=0),
        torch.tensor(labels_list, dtype=torch.long),
    )


@torch.no_grad()
def evaluate_cil(
    model:        TomatoConvNeXt,
    test_samples: List[Tuple[str, int]],
    device:       str,
    batch_size:   int = 64,
    use_autocast: bool = True,
) -> float:
    if not test_samples:
        return 0.0
    loader = DataLoader(
        _FlatDataset(test_samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                logits = model(imgs)
        else:
            logits = model(imgs.to(DTYPE))
        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += len(labels)
    return 100.0 * correct / total if total > 0 else 0.0


@torch.no_grad()
def evaluate_cil_masked(
    model:             TomatoConvNeXt,
    test_samples:      List[Tuple[str, int]],
    device:            str,
    allowed_class_ids: List[int],
    batch_size:        int = 64,
    use_autocast:      bool = True,
) -> float:
    if not test_samples or not allowed_class_ids:
        return 0.0
    loader = DataLoader(
        _FlatDataset(test_samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                logits = model(imgs)
        else:
            logits = model(imgs.to(DTYPE))
        mask = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
        mask[allowed_class_ids] = True
        masked_logits = logits.masked_fill(~mask.unsqueeze(0), float('-inf'))
        preds = masked_logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += len(labels)
    return 100.0 * correct / total if total > 0 else 0.0


@torch.no_grad()
def evaluate_cil_with_margins(
    model:        TomatoConvNeXt,
    test_samples: List[Tuple[str, int]],
    device:       str,
    batch_size:   int = 64,
    use_autocast: bool = True,
) -> Tuple[float, float, float, List[float], List[int]]:
    if not test_samples:
        return 0.0, 0.0, 0.0, [], []
    loader = DataLoader(
        _FlatDataset(test_samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    correct = total = 0
    positive_margin = 0
    margins_all: List[float] = []
    rival_ids_all: List[int] = []
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                logits = model(imgs)
        else:
            logits = model(imgs.to(DTYPE))
        logits_f = logits.float()
        preds = logits_f.argmax(dim=1)
        rival_logits = logits_f.clone()
        label_index = labels.view(-1, 1)
        true_logits = logits_f.gather(1, label_index).squeeze(1)
        rival_logits.scatter_(1, label_index, float('-inf'))
        rival_best = rival_logits.max(dim=1)
        rival_ids_all.extend(rival_best.indices.detach().cpu().tolist())
        rival_best = rival_best.values
        margins = true_logits - rival_best
        margins_all.extend(margins.detach().cpu().tolist())
        positive_margin += (margins > 0).sum().item()
        correct += (preds == labels).sum().item()
        total += len(labels)
    if total <= 0:
        return 0.0, 0.0, 0.0, [], []
    mean_margin = sum(margins_all) / len(margins_all) if margins_all else 0.0
    return (
        100.0 * correct / total,
        mean_margin,
        100.0 * positive_margin / total,
        margins_all,
        rival_ids_all,
    )


def masked_ce_loss(
    logits:         torch.Tensor,
    labels:         torch.Tensor,
    task_class_ids: List[int],
) -> torch.Tensor:
    mask   = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
    mask[task_class_ids] = True
    masked = logits.masked_fill(~mask.unsqueeze(0), float('-inf'))
    return F.cross_entropy(masked, labels)


def per_sample_masked_ce_loss(
    logits:                 torch.Tensor,
    labels:                 torch.Tensor,
    allowed_ids_per_sample: List[List[int]],
) -> torch.Tensor:
    mask = torch.zeros_like(logits, dtype=torch.bool)
    label_list = labels.detach().cpu().tolist()
    for row, class_ids in enumerate(allowed_ids_per_sample):
        allowed = set(int(cid) for cid in class_ids)
        allowed.add(int(label_list[row]))
        mask[row, sorted(allowed)] = True
    masked = logits.masked_fill(~mask, float('-inf'))
    return F.cross_entropy(masked, labels)


def replay_ce_loss(
    logits:             torch.Tensor,
    labels:             torch.Tensor,
    scope:              str,
    old_class_ids:      List[int],
    seen_class_ids:     List[int],
    all_task_class_ids: List[List[int]],
    class_to_task:      Dict[int, int],
) -> torch.Tensor:
    if scope == 'old':
        return masked_ce_loss(logits, labels, old_class_ids)
    if scope == 'seen':
        return masked_ce_loss(logits, labels, seen_class_ids)
    if scope == 'task':
        allowed_ids_per_sample: List[List[int]] = []
        for label in labels.detach().cpu().tolist():
            task_idx = class_to_task.get(int(label))
            if task_idx is not None and 0 <= task_idx < len(all_task_class_ids):
                allowed_ids_per_sample.append(list(all_task_class_ids[task_idx]))
            else:
                allowed_ids_per_sample.append([int(label)])
        return per_sample_masked_ce_loss(logits, labels, allowed_ids_per_sample)
    raise ValueError(f'Unsupported replay_loss_scope: {scope}')


def new_task_ce_loss(
    logits:         torch.Tensor,
    labels:         torch.Tensor,
    scope:          str,
    task_class_ids: List[int],
    seen_class_ids: List[int],
) -> torch.Tensor:
    if scope == 'task':
        return masked_ce_loss(logits, labels, task_class_ids)
    if scope == 'seen':
        return masked_ce_loss(logits, labels, seen_class_ids)
    raise ValueError(f'Unsupported new_loss_scope: {scope}')


def _clone_classifier_state(model: TomatoConvNeXt) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().clone()
        for key, value in model.model.classifier.state_dict().items()
    }


def _restore_classifier_state(
    model: TomatoConvNeXt,
    state: Dict[str, torch.Tensor],
) -> None:
    model.model.classifier.load_state_dict(state)


def _replay_only_calibrate_head(
    model:              TomatoConvNeXt,
    buffer:             SGFRBuffer,
    seen_class_ids:     List[int],
    all_task_class_ids: List[List[int]],
    steps:              int,
    batch_size:         int,
    lr:                 float,
    replay_loss_scope:  str,
    device:             str,
    use_autocast:       bool = True,
) -> None:
    if steps <= 0 or not buffer.buffer:
        return

    replay_class_ids: List[int] = sorted(buffer.buffer.keys())
    if not replay_class_ids:
        return

    optimizer = torch.optim.AdamW(
        model.model.classifier.parameters(),
        lr=lr, weight_decay=0.01,
    )

    model.train()
    for _ in range(steps):
        replay = buffer.get_replay_batch(batch_size)
        if replay is None:
            continue
        r_feats, r_labels = replay
        r_feats, r_labels = r_feats.to(device), r_labels.to(device)

        optimizer.zero_grad()
        if device == 'xpu' and use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                logits = model.model.classifier(r_feats)
                loss = replay_ce_loss(
                    logits, r_labels, replay_loss_scope,
                    replay_class_ids, seen_class_ids,
                    all_task_class_ids, buffer.class_to_task,
                )
        else:
            logits = model.model.classifier(r_feats.to(DTYPE))
            loss = replay_ce_loss(
                logits, r_labels, replay_loss_scope,
                replay_class_ids, seen_class_ids,
                all_task_class_ids, buffer.class_to_task,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.model.classifier.parameters(), 1.0)
        optimizer.step()


def measure_replay_calibrated_diagonal(
    model:              TomatoConvNeXt,
    buffer:             SGFRBuffer,
    test_samples:       List[Tuple[str, int]],
    seen_class_ids:     List[int],
    all_task_class_ids: List[List[int]],
    steps:              int,
    batch_size:         int,
    lr:                 float,
    replay_loss_scope:  str,
    device:             str,
    use_autocast:       bool = True,
) -> float:
    if steps <= 0 or not test_samples:
        return evaluate_cil(model, test_samples, device, use_autocast=use_autocast)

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
        return evaluate_cil(model, test_samples, device, use_autocast=use_autocast)
    finally:
        _restore_classifier_state(model, head_state)
        model.train(was_training)


def _spectral_project_head(
    model:  TomatoConvNeXt,
    buffer: SGFRBuffer,
) -> None:
    from src.models.convnext_model import CosineClassifier, SpectralClassifier

    if not buffer.bases:
        return

    clf = model.model.classifier
    if isinstance(clf, SpectralClassifier):
        return

    W   = clf.weight.data.float().cpu()   # [C, 768]

    for class_id, V_k in buffer.bases.items():
        if class_id >= W.shape[0]:
            continue
        V       = V_k.float()          # [768, k]
        wc      = W[class_id]          # [768]
        wc_proj = V @ (V.T @ wc)       # [768]
        if isinstance(clf, CosineClassifier):
            wc_proj = F.normalize(wc_proj, dim=0)
        W[class_id] = wc_proj

    with torch.no_grad():
        clf.weight.copy_(W.to(clf.weight.device, clf.weight.dtype))


def _register_bases_in_spectral_head(
    model:          TomatoConvNeXt,
    buffer:         SGFRBuffer,
    class_ids:      List[int],
) -> None:
    from src.models.convnext_model import SpectralClassifier

    clf = model.model.classifier
    if not isinstance(clf, SpectralClassifier):
        return

    n_registered = 0
    for c in class_ids:
        if c not in buffer.bases:
            continue
        V_k = buffer.bases[c]
        if V_k.shape[1] < clf.k_star:
            pad = torch.zeros(V_k.shape[0], clf.k_star - V_k.shape[1], dtype=V_k.dtype)
            V_k = torch.cat([V_k, pad], dim=1)
        elif V_k.shape[1] > clf.k_star:
            V_k = V_k[:, :clf.k_star]
        clf.set_basis(c, V_k.float())
        n_registered += 1
    if n_registered > 0:
        print(f'  [spectral-head] registered V_k for {n_registered} classes')


def _train_task_with_replay(
    model:          TomatoConvNeXt,
    task_feats:     torch.Tensor,
    task_labels:    torch.Tensor,
    task_class_ids: List[int],
    seen_class_ids: List[int],
    all_task_class_ids: List[List[int]],
    buffer:         SGFRBuffer,
    n_epochs:       int,
    batch_size:     int,
    lr:             float,
    replay_ratio:   float,
    lambda_replay:  float,
    replay_loss_scope: str,
    device:         str,
    new_loss_scope: str = 'task',
    use_autocast:   bool = True,
) -> None:
    if n_epochs == 0:
        return
    if new_loss_scope not in ('task', 'seen'):
        raise ValueError("new_loss_scope must be one of: task, seen")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-6,
    )

    n        = task_feats.shape[0]
    replay_n = max(1, int(batch_size * replay_ratio))

    replay_class_ids: List[int] = sorted(buffer.buffer.keys())

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm       = torch.randperm(n)
        total_loss = 0.0
        n_batches  = 0

        for start in range(0, n, batch_size):
            idx    = perm[start:start + batch_size]
            feats  = task_feats[idx].to(device)
            labels = task_labels[idx].to(device)

            optimizer.zero_grad()

            if device == 'xpu' and use_autocast:
                with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                    logits   = model.model.classifier(feats)
                    loss_new = new_task_ce_loss(
                        logits, labels, new_loss_scope,
                        task_class_ids, seen_class_ids,
                    )
            else:
                logits   = model.model.classifier(feats.to(DTYPE))
                loss_new = new_task_ce_loss(
                    logits, labels, new_loss_scope,
                    task_class_ids, seen_class_ids,
                )

            replay = buffer.get_replay_batch(replay_n)
            if replay is not None and replay_class_ids:
                r_feats, r_labels = replay
                r_feats, r_labels = r_feats.to(device), r_labels.to(device)
                if device == 'xpu' and use_autocast:
                    with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                        r_logits    = model.model.classifier(r_feats)
                        loss_replay = replay_ce_loss(
                            r_logits, r_labels, replay_loss_scope,
                            replay_class_ids, seen_class_ids,
                            all_task_class_ids, buffer.class_to_task,
                        )
                else:
                    r_logits    = model.model.classifier(r_feats.to(DTYPE))
                    loss_replay = replay_ce_loss(
                        r_logits, r_labels, replay_loss_scope,
                        replay_class_ids, seen_class_ids,
                        all_task_class_ids, buffer.class_to_task,
                    )
                loss = loss_new + lambda_replay * loss_replay
            else:
                loss = loss_new

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        if epoch % 5 == 0 or epoch == n_epochs:
            print(f'  Epoch {epoch:3d}/{n_epochs}  loss={avg_loss:.4f}')


def _load_stage1_test_accuracy(ckpt_dir: Path) -> float:
    candidates = list(ckpt_dir.glob('*_best.pth'))
    if not candidates:
        print('[WARN] Stage-1 checkpoint not found, R[0][0] set to -1')
        return -1.0
    ckpt = torch.load(str(sorted(candidates)[-1]), map_location='cpu')
    acc = ckpt.get('best_val_metric',
          ckpt.get('metrics', {}).get('accuracy', -1.0))
    return float(acc) if acc is not None and float(acc) >= 0 else -1.0

def _profile_inference(
    model: TomatoConvNeXt,
    device: str,
    n_warmup: int = 10,
    n_timed: int  = 50,
) -> dict:
    """Latency benchmark: ms/image at batch=1 and ms/image at batch=32."""
    model.eval()
    dummy_b1  = torch.zeros(1,  3, IMG_SIZE, IMG_SIZE, dtype=DTYPE, device=device)
    dummy_b32 = torch.zeros(32, 3, IMG_SIZE, IMG_SIZE, dtype=DTYPE, device=device)

    def _sync():
        if device == 'xpu' and hasattr(torch, 'xpu'):
            torch.xpu.synchronize()
        elif device == 'cuda':
            torch.cuda.synchronize()

    def _bench(x: torch.Tensor) -> float:
        with torch.no_grad():
            for _ in range(n_warmup):
                model(x)
            _sync()
            times = []
            for _ in range(n_timed):
                t0 = time.perf_counter()
                model(x)
                _sync()
                times.append((time.perf_counter() - t0) * 1000)
        return sum(times) / len(times)

    ms_b1  = _bench(dummy_b1)
    ms_b32 = _bench(dummy_b32) / 32  # per image
    return {
        'ms_b1':  round(ms_b1,  3),
        'ms_b32': round(ms_b32, 3),
    }


def run_sgfr_leafnet(
    run_id:          int,
    seed:            int,
    budget:          int        = 50,
    n_epochs:        int        = 10,
    batch_size:      int        = 64,
    lr:              float      = 3e-4,
    replay_ratio:    float      = 0.3,
    lambda_replay:   float      = 2.0,
    device:          str        = 'xpu',
    psize:           bool       = True,
    k_star:          int        = K_STAR_DEFAULT,
    save_dir:        Optional[Path] = None,
    resume:          bool       = False,
    cosine_head:     bool       = False,
    adaptive_kstar:  bool       = False,
    proj_geom:       bool       = False,
    weighted_replay: bool       = False,
    alpha:           float      = 0.5,
    spectral_proj:   bool       = False,
    imagenet_only:   bool       = False,
    strategy:        str        = 'sgfr',   # 'sgfr' | 'kcenter' | 'random'
    save_checkpoints: bool      = True,
    replay_balance:  str        = 'task',
    spectral_head:   bool       = False,
    adaptive_epochs: bool       = False,
    target_steps:    int        = 5000,
    replay_loss_scope: str      = 'old',
    new_loss_scope: str         = 'task',
    calibrate_diagonal: bool    = False,
    calibration_steps: int      = 200,
    calibration_lr: Optional[float] = None,
) -> dict:
    if replay_loss_scope not in ('task', 'old', 'seen'):
        raise ValueError("replay_loss_scope must be one of: task, old, seen")
    if new_loss_scope not in ('task', 'seen'):
        raise ValueError("new_loss_scope must be one of: task, seen")
    if calibration_lr is None:
        calibration_lr = lr
    protocol_fields = attach_fingerprints(
        make_sgfr_leafnet_protocol(
            budget=budget,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            replay_ratio=replay_ratio,
            lambda_replay=lambda_replay,
            device=device,
            psize=psize,
            k_star=k_star,
            cosine_head=cosine_head,
            adaptive_kstar=adaptive_kstar,
            proj_geom=proj_geom,
            weighted_replay=weighted_replay,
            alpha=alpha,
            spectral_proj=spectral_proj,
            imagenet_only=imagenet_only,
            strategy=strategy,
            replay_balance=replay_balance,
            spectral_head=spectral_head,
            adaptive_epochs=adaptive_epochs,
            target_steps=target_steps,
            replay_loss_scope=replay_loss_scope,
            new_loss_scope=new_loss_scope,
            calibrate_diagonal=calibrate_diagonal,
            calibration_steps=calibration_steps,
            calibration_lr=calibration_lr,
        ),
        run_id=run_id,
        seed=seed,
    )

    torch.manual_seed(seed)
    _rnd.seed(seed)
    t0_run = time.time()

    T = len(LEAFNET_TASKS)

    _ckpt_base   = Path(save_dir) if save_dir else CKPT_CIL
    run_ckpt_dir = _ckpt_base / f'run_{run_id:02d}'
    if save_checkpoints:
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_path  = run_ckpt_dir / 'sgfr_resume.pt'

    le = IncrementalLabelEncoder(normalize=False)

    print(f'\n[Run {run_id}] Stage 1: scanning Tomato__ classes in LeafNet...')
    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, ['Tomato__'])
    if not tomato_raw:
        raise RuntimeError(
            f'No Tomato__ classes found in {LEAFNET_ROOT}. '
            f'Check: {LEAFNET_ROOT}'
        )
    tomato_classes = sorted({cls for _, cls in tomato_raw})
    le.fit_new(tomato_classes)
    n_tomato = len(tomato_classes)
    print(f'  Tomato classes ({n_tomato}): {tomato_classes}')

    model = _load_base_model(device, n_tomato_classes=n_tomato,
                             cosine_head=cosine_head, imagenet_only=imagenet_only,
                             spectral_head=spectral_head, spectral_k_star=k_star)

    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _tmp_opt = torch.optim.AdamW(model.parameters(), lr=lr)
        model, _ = ipex.optimize(model, optimizer=_tmp_opt, dtype=DTYPE)
        del _tmp_opt
        model.model.convnext.requires_grad_(False)
        print('[OK] IPEX optimize applied (backbone re-frozen)')

    buffer = SGFRBuffer(
        budget_per_class=budget,
        strategy=strategy,
        adaptive_kstar=adaptive_kstar,
        proj_geom=proj_geom,
        weighted_replay=weighted_replay,
        alpha=alpha,
        balance=replay_balance,
    )

    task_names: List[str]            = []
    task_test_cache: Dict[int, List] = {}
    task_times: Dict[str, float]     = {}
    task_masked_diagonal: Dict[str, float] = {}
    global_diagonal_gap: Dict[str, float]  = {}
    T_total = T + 1
    R = [[None] * T_total for _ in range(T_total)]
    margin_mean = [[None] * T_total for _ in range(T_total)]
    margin_positive_rate = [[None] * T_total for _ in range(T_total)]
    margin_source_matrix = [[None] * T_total for _ in range(T_total)]
    diagonal_margin_vectors: Dict[int, List[float]] = {}
    first_replay_margin_crossing: Dict[str, float] = {}
    first_replay_margin_gain: Dict[str, float] = {}
    calibrated_diagonal: Dict[str, float] = {}
    calibrated_diagonal_gain: Dict[str, float] = {}

    n_completed = 0
    _rs: dict = {}

    if resume and resume_path.exists():
        print(f'\n[Resume] Loading from {resume_path}')
        _rs = torch.load(str(resume_path), map_location='cpu', weights_only=False)
        require_matching_protocol(
            _rs,
            protocol_fields['protocol_fingerprint'],
            context=str(resume_path),
        )

        le_s = _rs['le']
        le.class_to_idx   = le_s['class_to_idx']
        le.idx_to_class   = {int(k): v for k, v in le_s['idx_to_class'].items()}
        le.num_classes    = le_s['num_classes']
        le.task_class_ids = le_s['task_class_ids']
        le.normalize      = le_s['normalize']

        task_names      = list(_rs['task_names'])
        task_test_cache = {int(k): v for k, v in _rs['task_test_cache'].items()}
        task_masked_diagonal = dict(_rs.get('task_masked_diagonal', {}))
        global_diagonal_gap  = dict(_rs.get('global_diagonal_gap', {}))

        saved_R = _rs['R']
        for i in range(min(len(saved_R), T_total)):
            for j in range(min(len(saved_R[i]), T_total)):
                R[i][j] = saved_R[i][j]

        saved_margin_mean = _rs.get('margin_mean', [])
        for i in range(min(len(saved_margin_mean), T_total)):
            for j in range(min(len(saved_margin_mean[i]), T_total)):
                margin_mean[i][j] = saved_margin_mean[i][j]

        saved_margin_positive_rate = _rs.get('margin_positive_rate', [])
        for i in range(min(len(saved_margin_positive_rate), T_total)):
            for j in range(min(len(saved_margin_positive_rate[i]), T_total)):
                margin_positive_rate[i][j] = saved_margin_positive_rate[i][j]

        saved_margin_source = _rs.get('margin_source_matrix', [])
        for i in range(min(len(saved_margin_source), T_total)):
            for j in range(min(len(saved_margin_source[i]), T_total)):
                margin_source_matrix[i][j] = saved_margin_source[i][j]

        diagonal_margin_vectors = {
            int(k): [float(vv) for vv in v]
            for k, v in _rs.get('diagonal_margin_vectors', {}).items()
        }
        first_replay_margin_crossing = dict(_rs.get('first_replay_margin_crossing', {}))
        first_replay_margin_gain = dict(_rs.get('first_replay_margin_gain', {}))
        calibrated_diagonal = dict(_rs.get('calibrated_diagonal', {}))
        calibrated_diagonal_gain = dict(_rs.get('calibrated_diagonal_gain', {}))

        n_completed = int(_rs['n_completed'])

        print(f'  Tasks completed: {n_completed}/{T_total}')
        print(f'  Resuming from task {n_completed + 1}')
    elif resume:
        print(f'\n[Resume] No checkpoint at {resume_path}; starting fresh')

    def _save_sgfr_state(completed_tasks: int) -> None:
        s = {
            **protocol_fields,
            'run_id':     run_id,
            'seed':       seed,
            'hyperparams': {
                'n_epochs': n_epochs, 'batch_size': batch_size,
                'lr': lr, 'budget': budget, 'psize': psize,
                'k_star': k_star, 'replay_ratio': replay_ratio,
                'lambda_replay': lambda_replay,
                'replay_loss_scope': replay_loss_scope,
                'new_loss_scope': new_loss_scope,
                'calibrate_diagonal': calibrate_diagonal,
                'calibration_steps': calibration_steps,
                'calibration_lr': calibration_lr,
            },
            'le': {
                'normalize':      le.normalize,
                'class_to_idx':   le.class_to_idx,
                'idx_to_class':   {str(k): v for k, v in le.idx_to_class.items()},
                'num_classes':    le.num_classes,
                'task_class_ids': le.task_class_ids,
            },
            'task_names':       list(task_names),
            'task_test_cache':  {str(k): v for k, v in task_test_cache.items()},
            'task_masked_diagonal': dict(task_masked_diagonal),
            'global_diagonal_gap':  dict(global_diagonal_gap),
            'R':                [[R[i][j] for j in range(T_total)] for i in range(T_total)],
            'margin_mean':      [[margin_mean[i][j] for j in range(T_total)] for i in range(T_total)],
            'margin_positive_rate': [[margin_positive_rate[i][j] for j in range(T_total)] for i in range(T_total)],
            'margin_source_matrix': [[margin_source_matrix[i][j] for j in range(T_total)] for i in range(T_total)],
            'diagonal_margin_vectors': {str(k): v for k, v in diagonal_margin_vectors.items()},
            'first_replay_margin_crossing': dict(first_replay_margin_crossing),
            'first_replay_margin_gain': dict(first_replay_margin_gain),
            'calibrated_diagonal': dict(calibrated_diagonal),
            'calibrated_diagonal_gain': dict(calibrated_diagonal_gain),
            'n_completed':      completed_tasks,
            'model_state_dict': model.state_dict(),
            'buffer': {
                'buffer':        {str(k): v for k, v in buffer.buffer.items()},
                'bases':         {str(k): v.cpu() for k, v in buffer.bases.items()},
                'k_star_map':    buffer.k_star_map,
                'class_to_task': buffer.class_to_task,
            },
        }
        torch.save(s, resume_path)

    if n_completed > 0 and _rs and 'model_state_dict' in _rs:
        print(f'[Resume] Restoring model from checkpoint...')
        n_classes_restored = _rs.get('le', {}).get('num_classes', n_tomato)
        if n_classes_restored != n_tomato:
            print(f'  Reinitializing model: {n_tomato} -> {n_classes_restored} classes (from resume)')
            model = TomatoConvNeXt(
                num_classes=n_classes_restored, pretrained=False, cosine_head=cosine_head,
                spectral_head=spectral_head, spectral_k_star=k_star,
            )
            model.model.convnext.requires_grad_(False)

        ckpt_state = _rs['model_state_dict']
        ckpt_state = {k.replace('_orig_mod.', ''): v for k, v in ckpt_state.items()}

        model.load_state_dict(ckpt_state, strict=False)
        model = model.to(DTYPE).to(device)

        print(f'  Model restored ({n_classes_restored} classes), cast to {DTYPE}, on {device}')

        if 'buffer' in _rs:
            buf_data = _rs['buffer']
            buffer.buffer        = {int(k): v for k, v in buf_data['buffer'].items()}
            buffer.bases         = {int(k): v.to(device) for k, v in buf_data['bases'].items()}
            buffer.k_star_map    = {int(k): v for k, v in buf_data['k_star_map'].items()}
            buffer.class_to_task = {int(k): v for k, v in buf_data.get('class_to_task', {}).items()}
            n_buf_classes = len(buffer.buffer)
            print(f'  Buffer restored ({n_buf_classes} classes)')

            if spectral_head:
                _register_bases_in_spectral_head(
                    model, buffer, sorted(buffer.bases.keys())
                )

    if n_completed == 0:
        print(f'\n[Run {run_id}] Task 0 (Tomato): extracting features...')
        tomato_labeled = _assign_labels(tomato_raw, le)
        tomato_train, tomato_val, tomato_test = _stratified_split(tomato_labeled, seed=seed)

        tomato_feats, tomato_labels_t = extract_features(
            model, tomato_train, device, batch_size=batch_size,
        )
        print(f'  Tomato features: {tomato_feats.shape}')

        class_to_feats_t:  Dict[int, List[torch.Tensor]] = defaultdict(list)
        class_to_labels_t: Dict[int, List[int]]          = defaultdict(list)
        for feat, lbl in zip(tomato_feats, tomato_labels_t.tolist()):
            class_to_feats_t[lbl].append(feat)
            class_to_labels_t[lbl].append(lbl)

        tomato_class_ids = le.task_class_ids[0]
        tomato_class_sizes = {cid: len(class_to_feats_t[cid]) for cid in tomato_class_ids if cid in class_to_feats_t}
        if psize and tomato_class_sizes:
            tomato_k_star_map = {cid: k_star for cid in tomato_class_sizes}
            tomato_budgets = compute_budgets_proportional(
                tomato_class_sizes,
                B_total=buffer.budget_per_class * len(tomato_class_sizes),
                k_star_map=tomato_k_star_map,
            )
        else:
            tomato_budgets = {cid: buffer.budget_per_class for cid in tomato_class_sizes}

        task_names.append('Tomato')
        task_test_cache[0] = tomato_test

    _use_autocast = _HAS_IPEX and device == 'xpu'
    if n_completed > 0 and R[0][0] is not None:
        print(f'  R[0][0] (Tomato, from resume): {R[0][0]:.2f}%')
    else:
        if imagenet_only:
            if n_completed == 0:
                tomato_class_ids = le.task_class_ids[0]
                if adaptive_epochs:
                    _steps_per_epoch = max(1, len(tomato_train) // batch_size)
                    _n_epochs_task   = max(n_epochs, target_steps // _steps_per_epoch)
                else:
                    _n_epochs_task = n_epochs
                print(f'  [ImageNet] Training Tomato head ({_n_epochs_task} epochs, no replay; correct CIL protocol)...')
                _train_task_with_replay(
                model=model,
                task_feats=tomato_feats,
                task_labels=tomato_labels_t,
                task_class_ids=tomato_class_ids,
                seen_class_ids=tomato_class_ids,
                all_task_class_ids=le.task_class_ids,
                buffer=buffer,
                n_epochs=_n_epochs_task,
                batch_size=batch_size,
                lr=lr,
                replay_ratio=replay_ratio,
                lambda_replay=lambda_replay,
                replay_loss_scope=replay_loss_scope,
                device=device,
                new_loss_scope=new_loss_scope,
                use_autocast=_use_autocast,
            )
            r00 = evaluate_cil(model, task_test_cache[0], device, use_autocast=_use_autocast)
            print(f'  R[0][0] (Tomato, ImageNet backbone): {r00:.2f}%')
        else:
            r00 = _load_stage1_test_accuracy(CKPT_S1)
            print(f'  R[0][0] (Tomato @ Stage-1, from ckpt): {r00:.2f}%')
        R[0][0] = round(r00, 3)

    if n_completed == 0 and 0 in task_test_cache:
        _, margin_00, pos_margin_00, margins_00, rivals_00 = evaluate_cil_with_margins(
            model, task_test_cache[0], device, use_autocast=_use_autocast,
        )
        margin_mean[0][0] = round(margin_00, 5)
        margin_positive_rate[0][0] = round(pos_margin_00, 3)
        margin_source_matrix[0][0] = summarize_margin_sources(
            margins_00, rivals_00, eval_task_idx=0, all_task_class_ids=le.task_class_ids,
        )
        diagonal_margin_vectors[0] = margins_00
        print(f'  margin[0][0] mean={margin_00:.4f}  '
              f'positive={pos_margin_00:.2f}%')

        tomato_class_ids = le.task_class_ids[0]
        r00_masked = evaluate_cil_masked(
            model, task_test_cache[0], device, tomato_class_ids,
            use_autocast=_use_autocast,
        )
        task_masked_diagonal['Tomato'] = round(r00_masked, 3)
        global_diagonal_gap['Tomato'] = round(r00_masked - R[0][0], 3)
        print(f'  R_masked[0][0] (Tomato classes only): {r00_masked:.2f}%  '
              f'gap={global_diagonal_gap["Tomato"]:.2f} pp')

    if n_completed == 0:
        for class_id in tomato_class_ids:
            if class_id not in class_to_feats_t:
                continue
            feats_t  = torch.stack(class_to_feats_t[class_id])
            labels_t = torch.tensor(class_to_labels_t[class_id], dtype=torch.long)
            buffer.build_and_store(
                class_id, feats_t, labels_t, k_star,
                merge=False, budget=tomato_budgets.get(class_id),
                task_idx=0,
            )
        print(f'  Tomato in buffer (post-training): {buffer}')

        if spectral_head:
            _register_bases_in_spectral_head(model, buffer, tomato_class_ids)

        if calibrate_diagonal:
            r00_cal = measure_replay_calibrated_diagonal(
                model=model,
                buffer=buffer,
                test_samples=task_test_cache[0],
                seen_class_ids=tomato_class_ids,
                all_task_class_ids=le.task_class_ids,
                steps=calibration_steps,
                batch_size=batch_size,
                lr=calibration_lr,
                replay_loss_scope=replay_loss_scope,
                device=device,
                use_autocast=_use_autocast,
            )
            calibrated_diagonal['Tomato'] = round(r00_cal, 3)
            calibrated_diagonal_gain['Tomato'] = round(r00_cal - R[0][0], 3)
            print(f'  R_cal[0][0] (Tomato, replay-only head calibration): '
                  f'{r00_cal:.2f}%  gain={calibrated_diagonal_gain["Tomato"]:.2f} pp')

    if n_completed == 0 and save_checkpoints:
        _save_sgfr_state(completed_tasks=0)

    is_resume_no_ipex = not (_HAS_IPEX and device == 'xpu')
    for t, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        r_idx = t + 1

        if r_idx <= n_completed:
            print(f'[Resume] Task {r_idx} ({task_name}) already completed, skipping')
            if task_name not in task_names:
                task_names.append(task_name)
            continue

        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        if not raw:
            print(f'[WARN] Task {r_idx} ({task_name}): no images found, skipping')
            for i in range(r_idx + 1):
                R[i][r_idx] = R[i][r_idx - 1] if r_idx > 0 else 0.0
            task_names.append(task_name)
            continue

        t_task_start = time.time()
        task_classes = sorted({cls for _, cls in raw})

        if len(le.task_class_ids) <= r_idx:
            le.fit_new(task_classes)
        labeled = _assign_labels(raw, le)

        train_raw, val_raw, test_raw = _stratified_split(labeled, seed=seed)

        task_class_ids = le.get_task_classes(r_idx)
        n_new          = le.n_new_for_last_task()

        task_test_cache[r_idx] = test_raw
        task_names.append(task_name)

        print(f'\n[Run {run_id}] Task {r_idx}/{T}: {task_name} arrived  '
              f'(n_new={n_new}, total_classes={le.num_classes}, '
              f'prefixes={prefixes})')
        print(f'  train={len(train_raw)}, val={len(val_raw)}, test={len(test_raw)}, '
              f'task_ids={task_class_ids}')

        if n_new > 0:
            expand_classifier_head(model, n_new)
            model.model.convnext.requires_grad_(False)
            model = model.to(DTYPE).to(device)

        print(f'  Extracting features...')
        task_feats, task_labels_t = extract_features(
            model, train_raw, device, batch_size=batch_size,
            use_autocast=not is_resume_no_ipex,
        )
        print(f'  Features shape: {task_feats.shape}')

        class_to_feats:  Dict[int, List[torch.Tensor]] = defaultdict(list)
        class_to_labels: Dict[int, List[int]]          = defaultdict(list)
        for feat, lbl in zip(task_feats, task_labels_t.tolist()):
            class_to_feats[lbl].append(feat)
            class_to_labels[lbl].append(lbl)

        prev_seen  = set(
            idx for k in range(r_idx) for idx in le.task_class_ids[k]
        )
        seen_class_ids = [
            idx for k in range(r_idx + 1) for idx in le.task_class_ids[k]
        ]
        class_sizes = {cid: len(feats) for cid, feats in class_to_feats.items()}
        if psize and class_sizes:
            task_k_star_map = {cid: k_star for cid in class_sizes}
            class_budgets = compute_budgets_proportional(
                class_sizes,
                B_total=buffer.budget_per_class * len(class_sizes),
                k_star_map=task_k_star_map,
            )
        else:
            class_budgets = {cid: buffer.budget_per_class for cid in class_sizes}

        if adaptive_epochs:
            _steps_per_epoch = max(1, len(train_raw) // batch_size)
            n_epochs_task = max(n_epochs, target_steps // _steps_per_epoch)
            if n_epochs_task != n_epochs:
                print(f'  [adaptive-epochs] {len(train_raw)} samples -> {n_epochs_task} epochs '
                      f'(~{_steps_per_epoch} steps/epoch, target={target_steps})')
        else:
            n_epochs_task = n_epochs

        try:
            _train_task_with_replay(
                model=model,
                task_feats=task_feats,
                task_labels=task_labels_t,
                task_class_ids=task_class_ids,
                seen_class_ids=seen_class_ids,
                all_task_class_ids=le.task_class_ids,
                buffer=buffer,
                n_epochs=n_epochs_task,
                batch_size=batch_size,
                lr=lr,
                replay_ratio=replay_ratio,
                lambda_replay=lambda_replay,
                replay_loss_scope=replay_loss_scope,
                device=device,
                new_loss_scope=new_loss_scope,
                use_autocast=not is_resume_no_ipex,
            )
        except KeyboardInterrupt:
            print(f'\n\n[Interrupted] Task {r_idx} ({task_name}) interrupted')
            if save_checkpoints:
                print(f'Saving state to {resume_path}...')
                _save_sgfr_state(completed_tasks=r_idx - 1)
                print(f'[Interrupted] State saved -> {resume_path}')
                print(f'To resume: run the same command with --resume')
            else:
                print('[Interrupted] save_checkpoints=False; state was not saved.')
            raise

        if spectral_proj:
            _spectral_project_head(model, buffer)

        for class_id in task_class_ids:
            if class_id not in class_to_feats:
                continue
            feats_t  = torch.stack(class_to_feats[class_id])
            labels_t = torch.tensor(class_to_labels[class_id], dtype=torch.long)
            merge    = class_id in prev_seen
            buffer.build_and_store(
                class_id, feats_t, labels_t, k_star,
                merge=merge, budget=class_budgets.get(class_id),
                task_idx=r_idx,
            )
        print(f'  Buffer (post-training): {buffer}')

        if spectral_head:
            _register_bases_in_spectral_head(model, buffer, task_class_ids)

        for i in range(r_idx + 1):
            acc, mean_margin, pos_margin, margins, rivals = evaluate_cil_with_margins(
                model, task_test_cache[i], device, use_autocast=not is_resume_no_ipex,
            )
            R[i][r_idx] = round(acc, 3)
            margin_mean[i][r_idx] = round(mean_margin, 5)
            margin_positive_rate[i][r_idx] = round(pos_margin, 3)
            margin_source_matrix[i][r_idx] = summarize_margin_sources(
                margins, rivals, eval_task_idx=i, all_task_class_ids=le.task_class_ids,
            )
            print(f'  R[{i}][{r_idx}] ({task_names[i]}): {acc:.2f}%')
            print(f'    margin mean={mean_margin:.4f}  positive={pos_margin:.2f}%')

            if i == r_idx:
                diagonal_margin_vectors[i] = margins
            elif i == r_idx - 1 and i in diagonal_margin_vectors:
                prev_margins = diagonal_margin_vectors[i]
                n_compare = min(len(prev_margins), len(margins))
                if n_compare > 0:
                    crossed = sum(
                        1 for before, after in zip(prev_margins[:n_compare], margins[:n_compare])
                        if before < 0.0 and after > 0.0
                    )
                    crossing = 100.0 * crossed / n_compare
                    diag_margin = margin_mean[i][i]
                    first_replay_margin_crossing[task_names[i]] = round(crossing, 3)
                    if diag_margin is not None:
                        first_replay_margin_gain[task_names[i]] = round(
                            mean_margin - float(diag_margin), 5
                        )
                    print(f'    first-replay crossing={crossing:.2f}%  '
                          f'margin_gain={first_replay_margin_gain.get(task_names[i], 0.0):.4f}')

        diag_masked = evaluate_cil_masked(
            model, task_test_cache[r_idx], device, task_class_ids,
            use_autocast=not is_resume_no_ipex,
        )
        task_masked_diagonal[task_name] = round(diag_masked, 3)
        global_diagonal_gap[task_name] = round(diag_masked - R[r_idx][r_idx], 3)
        print(f'  R_masked[{r_idx}][{r_idx}] ({task_name} classes only): '
              f'{diag_masked:.2f}%  gap={global_diagonal_gap[task_name]:.2f} pp')

        if calibrate_diagonal:
            diag_cal = measure_replay_calibrated_diagonal(
                model=model,
                buffer=buffer,
                test_samples=task_test_cache[r_idx],
                seen_class_ids=seen_class_ids,
                all_task_class_ids=le.task_class_ids,
                steps=calibration_steps,
                batch_size=batch_size,
                lr=calibration_lr,
                replay_loss_scope=replay_loss_scope,
                device=device,
                use_autocast=not is_resume_no_ipex,
            )
            calibrated_diagonal[task_name] = round(diag_cal, 3)
            calibrated_diagonal_gain[task_name] = round(diag_cal - R[r_idx][r_idx], 3)
            print(f'  R_cal[{r_idx}][{r_idx}] ({task_name}, replay-only head calibration): '
                  f'{diag_cal:.2f}%  gain={calibrated_diagonal_gain[task_name]:.2f} pp')

        task_times[task_name] = round(time.time() - t_task_start, 1)

        if save_checkpoints:
            ckpt_dir = (save_dir or CKPT_CIL) / f'run_{run_id:02d}'
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'task':             r_idx,
                'task_name':        task_name,
                'run_id':           run_id,
                'seed':             seed,
                'num_classes':      le.num_classes,
                'task_class_ids':   le.task_class_ids,
                'budget':           budget,
            }, ckpt_dir / f'task{r_idx:02d}_{task_name.lower()}.pth')

            _save_sgfr_state(completed_tasks=r_idx)

    T_done = len(task_names)

    final_accs = {
        task_names[i]: R[i][T_done - 1]
        for i in range(T_done)
        if R[i][T_done - 1] is not None
    }
    avg_acc = sum(final_accs.values()) / len(final_accs) if final_accs else 0.0

    bwt_vals = []
    for i in range(T_done - 1):
        if R[i][i] is not None and R[i][T_done - 1] is not None and R[i][i] >= 0:
            bwt_vals.append(R[i][T_done - 1] - R[i][i])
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

    # Forgetting: F_i = max(R[i][t], t=i..T-1) - R[i][T-1]
    forgetting_per_task: Dict[str, float] = {}
    forgetting_vals = []
    for i in range(T_done - 1):
        t_start = 1 if i == 0 else i
        valid = [R[i][t] for t in range(t_start, T_done) if R[i][t] is not None]
        if not valid:
            continue
        best  = max(valid)
        final = R[i][T_done - 1]
        if final is not None:
            f_i = best - final
            forgetting_per_task[task_names[i]] = round(f_i, 3)
            forgetting_vals.append(f_i)
    avg_forgetting = sum(forgetting_vals) / len(forgetting_vals) if forgetting_vals else 0.0

    elapsed = time.time() - t0_run
    budget_mode = 'psize' if psize else 'uniform'


    plasticity_per_task = {
        task_names[i]: R[i][i]
        for i in range(T_done)
        if R[i][i] is not None
    }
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

    print(f'  Profiling inference latency...')
    infer_profile = _profile_inference(model, device)

    # Buffer stats (ConvNeXt-Tiny feature dim = 768, float32 = 4 bytes)
    buf_n  = buffer.total_size
    buf_mb = round(buf_n * 768 * 4 / 1e6, 2)

    # Model params
    total_params = sum(p.numel() for p in model.parameters())
    head_params  = sum(p.numel() for p in model.model.classifier.parameters())

    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:.2f}%  '
          f'Forgetting={avg_forgetting:.2f}%  Classes={le.num_classes}  Mode={budget_mode}')
    print(f'  Inference: b1={infer_profile["ms_b1"]:.1f}ms  '
          f'b32={infer_profile["ms_b32"]:.2f}ms/img')
    print(f'  Buffer: {buf_n} exemplars ({buf_mb} MB)  '
          f'Params total={total_params:,}  head={head_params:,}')

    return {
        'run_id':                 run_id,
        'seed':                   seed,
        'method':                 f'sgfr_leafnet_{budget_mode}{"_cosine" if cosine_head else ""}',
        **protocol_fields,
        'sgfr_a_flags':           {
            'adaptive_kstar':  adaptive_kstar,
            'proj_geom':       proj_geom,
            'weighted_replay': weighted_replay,
            'alpha':           alpha,
            'spectral_proj':   spectral_proj,
            'strategy':        strategy,
            'replay_loss_scope': replay_loss_scope,
            'new_loss_scope': new_loss_scope,
        },
        'budget':                 budget,
        'budget_mode':            budget_mode,
        'replay_loss_scope':      replay_loss_scope,
        'new_loss_scope':         new_loss_scope,
        'calibrate_diagonal':     calibrate_diagonal,
        'calibration_steps':      calibration_steps,
        'calibration_lr':         calibration_lr,
        'device':                 device,
        'elapsed_s':              round(elapsed, 1),
        'accuracy':               final_accs,
        'avg_acc':                round(avg_acc, 5),
        'bwt':                    round(bwt, 3),
        'forgetting':             {k: round(v, 3) for k, v in forgetting_per_task.items()},
        'avg_forgetting':         round(avg_forgetting, 3),
        'plasticity_per_task':    plasticity_per_task,
        'task_masked_diagonal':   task_masked_diagonal,
        'global_diagonal_gap':    global_diagonal_gap,
        'calibrated_diagonal':    calibrated_diagonal,
        'calibrated_diagonal_gain': calibrated_diagonal_gain,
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
        'inference_ms_b1':        infer_profile['ms_b1'],
        'inference_ms_b32':       infer_profile['ms_b32'],
        'buffer_n_exemplars':     buf_n,
        'buffer_mb':              buf_mb,
        'model_params_total':     total_params,
        'model_params_head':      head_params,
        'num_classes':            le.num_classes,
        'task_names':             task_names,
        'task_class_ids':         le.task_class_ids,
        'R_matrix':               [[R[i][j] for j in range(T_done)] for i in range(T_done)],
    }
