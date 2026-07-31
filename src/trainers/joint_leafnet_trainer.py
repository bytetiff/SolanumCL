
from __future__ import annotations

import sys
import time
import random as _rnd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import TomatoConvNeXt

from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_ROOT, CKPT_S1, LEAFNET_TASKS,
    DTYPE, TRAIN_TF, TEST_TF,
    _FlatDataset, _scan_leafnet_prefix, _stratified_split,
)

TOMATO_PREFIX    = ['Tomato__']
N_TOTAL_CLASSES  = 88
N_STAGE1_CLASSES = 11
FEAT_DIM         = 768  # ConvNeXt-Tiny pooler_output dim


def _build_full_dataset(
    seed: int,
) -> Tuple[List, List, List, IncrementalLabelEncoder, Dict[str, List[int]]]:
    le = IncrementalLabelEncoder(normalize=False)

    all_train, all_val, all_test = [], [], []
    task_class_ids: Dict[str, List[int]] = {}

    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_classes = sorted({cls for _, cls in tomato_raw})
    le.fit_new(tomato_classes)
    tomato_labeled = [(p, le.transform(c)) for p, c in tomato_raw]
    tr, va, te = _stratified_split(tomato_labeled, seed=seed)
    all_train.extend(tr)
    all_val.extend(va)
    all_test.extend(te)
    task_class_ids['Tomato'] = sorted({lbl for _, lbl in tomato_labeled})

    # Tasks 1-13
    for task_name, prefixes in LEAFNET_TASKS:
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_classes = sorted({cls for _, cls in raw})
        le.fit_new(task_classes)
        labeled = [(p, le.transform(c)) for p, c in raw]
        tr, va, te = _stratified_split(labeled, seed=seed)
        all_train.extend(tr)
        all_val.extend(va)
        all_test.extend(te)
        task_class_ids[task_name] = sorted({lbl for _, lbl in labeled})

    return all_train, all_val, all_test, le, task_class_ids


def _build_model(
    n_classes: int,
    device: str,
    freeze_backbone: bool,
) -> TomatoConvNeXt:
    model = TomatoConvNeXt(num_classes=N_STAGE1_CLASSES, pretrained=False)

    ckpt_candidates = sorted(CKPT_S1.glob('best_*.pth')) if CKPT_S1.exists() else []
    if ckpt_candidates:
        ckpt = torch.load(str(ckpt_candidates[-1]), map_location='cpu', weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        model_state = model.state_dict()
        filtered = {k: v for k, v in state.items()
                    if k in model_state and v.shape == model_state[k].shape}
        model.load_state_dict(filtered, strict=False)
        print(f'  [Joint] Loaded Stage-1 backbone from {ckpt_candidates[-1].name}')
    else:
        print(f'  [WARN] No Stage-1 checkpoint found at {CKPT_S1}')

    model = model.to(device)

    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        opt_tmp = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=opt_tmp, dtype=DTYPE)
        del opt_tmp

    if freeze_backbone:
        model.model.convnext.requires_grad_(False)
        print(f'  [Joint] Backbone frozen (IPEX BF16)')
    else:
        print(f'  [Joint] Full fine-tune (backbone + classifier)')

    return model


def _build_head(n_classes: int, device: str) -> nn.Linear:
    head = nn.Linear(FEAT_DIM, n_classes)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    return head.to(device)


@torch.no_grad()
def _extract_features(
    model: TomatoConvNeXt,
    samples: List[Tuple[str, int]],
    device: str,
    batch_size: int = 64,
    desc: str = 'Extracting',
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    loader = DataLoader(_FlatDataset(samples, TEST_TF),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    all_feats, all_labels = [], []
    for imgs, labels in tqdm(loader, desc=f'  {desc}', unit='batch', leave=False):
        imgs = imgs.to(device)
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            out = model.model.convnext(pixel_values=imgs)
        feats = out.pooler_output.float().cpu()
        all_feats.append(feats)
        all_labels.append(labels)
    return torch.cat(all_feats), torch.cat(all_labels)


def _train_epoch_full(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    pbar: 'tqdm' = None,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            logits = model(imgs)
            loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(loss=f'{loss.item():.4f}', refresh=False)
    return total_loss / max(n_batches, 1)


def _train_epoch_cached(
    head: nn.Module,
    feats: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    batch_size: int,
    pbar: 'tqdm' = None,
) -> float:
    head.train()
    idx      = torch.randperm(len(feats))
    feats_s  = feats[idx]
    labels_s = labels[idx]
    total_loss = 0.0
    n_batches  = 0
    for start in range(0, len(feats_s), batch_size):
        f = feats_s[start:start + batch_size].to(device)
        l = labels_s[start:start + batch_size].to(device)
        optimizer.zero_grad()
        logits = head(f)
        loss   = criterion(logits, l)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1
        if pbar is not None:
            pbar.update(1)
            pbar.set_postfix(loss=f'{loss.item():.4f}', refresh=False)
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def _evaluate_cached(
    head: nn.Module,
    feats: torch.Tensor,
    labels: torch.Tensor,
    device: str,
    batch_size: int = 512,
) -> float:
    head.eval()
    correct = total = 0
    for start in range(0, len(feats), batch_size):
        f = feats[start:start + batch_size].to(device)
        l = labels[start:start + batch_size]
        logits = head(f)
        preds  = logits.argmax(1).cpu()
        correct += (preds == l).sum().item()
        total   += l.size(0)
    return 100.0 * correct / max(total, 1)


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    samples: List[Tuple[str, int]],
    device: str,
    batch_size: int = 64,
) -> float:
    if not samples:
        return 0.0
    model.eval()
    loader = DataLoader(_FlatDataset(samples, TEST_TF),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    correct = total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            logits = model(imgs)
        preds = logits.argmax(1).cpu()
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / max(total, 1)


def run_joint_leafnet(
    run_id: int = 1,
    seed: int = 42,
    n_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
    device: str = 'xpu',
    freeze_backbone: bool = False,
    save_dir: Optional[Path] = None,
    resume: bool = False,
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)

    if save_dir:
        save_dir = Path(save_dir) / f'run_{run_id:02d}'
        save_dir.mkdir(parents=True, exist_ok=True)

    resume_path = (save_dir / 'joint_resume.pt') if save_dir else None
    t_start = time.time()

    print(f'  Building full dataset (seed={seed})...')
    train_data, val_data, test_data, le, task_class_ids = _build_full_dataset(seed)
    n_classes = le.num_classes
    print(f'  Total: {len(train_data)} train / {len(val_data)} val / {len(test_data)} test  '
          f'classes={n_classes}')

    model = _build_model(n_classes, device, freeze_backbone)

    if freeze_backbone:
        print(f'  Extracting features (train)...')
        train_feats, train_labels = _extract_features(
            model, train_data, device, batch_size, desc='train')
        print(f'  Extracting features (val)...')
        val_feats, val_labels = _extract_features(
            model, val_data, device, batch_size, desc='val')
        print(f'  Feature cache: train={train_feats.shape}  val={val_feats.shape}')

        head      = _build_head(n_classes, device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        criterion = nn.CrossEntropyLoss()
        start_epoch = 0

        if resume and resume_path and resume_path.exists():
            ckpt = torch.load(str(resume_path), map_location='cpu', weights_only=False)
            head.load_state_dict(ckpt['head_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            start_epoch = ckpt['epoch'] + 1
            print(f'  Resumed from epoch {start_epoch}')

        best_val_acc = 0.0
        best_head_state = None
        epoch_times = []
        n_batches_ep = (len(train_feats) + batch_size - 1) // batch_size

        epoch_bar = tqdm(range(start_epoch, n_epochs), desc=f'  Run {run_id}',
                         unit='epoch', position=0, leave=True)
        for epoch in epoch_bar:
            t_epoch   = time.time()
            batch_bar = tqdm(total=n_batches_ep,
                             desc=f'    Epoch {epoch+1:02d}/{n_epochs}',
                             unit='batch', position=1, leave=False)
            loss = _train_epoch_cached(
                head, train_feats, train_labels, optimizer, criterion,
                device, batch_size, pbar=batch_bar)
            batch_bar.close()

            val_acc = _evaluate_cached(head, val_feats, val_labels, device)
            scheduler.step()

            epoch_times.append(time.time() - t_epoch)
            remaining = (sum(epoch_times) / len(epoch_times)) * (n_epochs - epoch - 1) / 60

            new_best = val_acc > best_val_acc
            if new_best:
                best_val_acc    = val_acc
                best_head_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

            epoch_bar.set_postfix(
                loss=f'{loss:.4f}',
                val=f'{val_acc:.1f}%',
                best=f'{best_val_acc:.1f}%',
                eta=f'{remaining:.0f}m',
                new='✓' if new_best else '',
            )

            if save_dir and (epoch + 1) % 5 == 0:
                torch.save({
                    'epoch':                epoch,
                    'head_state_dict':      head.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }, str(resume_path))

        epoch_bar.close()
        if best_head_state is not None:
            head.load_state_dict(best_head_state)
            head.to(device)

        model.model.classifier = head
        model.num_classes = n_classes

    else:
        train_loader = DataLoader(
            _FlatDataset(train_data, TRAIN_TF),
            batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True,
        )
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer  = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
        criterion  = nn.CrossEntropyLoss()
        start_epoch = 0

        if resume and resume_path and resume_path.exists():
            ckpt = torch.load(str(resume_path), map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            start_epoch = ckpt['epoch'] + 1
            print(f'  Resumed from epoch {start_epoch}')

        best_val_acc  = 0.0
        best_state    = None
        epoch_times   = []
        n_batches_ep  = len(train_loader)

        epoch_bar = tqdm(range(start_epoch, n_epochs), desc=f'  Run {run_id}',
                         unit='epoch', position=0, leave=True)
        for epoch in epoch_bar:
            t_epoch   = time.time()
            batch_bar = tqdm(total=n_batches_ep,
                             desc=f'    Epoch {epoch+1:02d}/{n_epochs}',
                             unit='batch', position=1, leave=False)
            loss = _train_epoch_full(model, train_loader, optimizer, criterion,
                                     device, pbar=batch_bar)
            batch_bar.close()

            val_acc = _evaluate(model, val_data, device, batch_size)
            scheduler.step()

            epoch_times.append(time.time() - t_epoch)
            remaining = (sum(epoch_times) / len(epoch_times)) * (n_epochs - epoch - 1) / 60

            new_best = val_acc > best_val_acc
            if new_best:
                best_val_acc = val_acc
                best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            epoch_bar.set_postfix(
                loss=f'{loss:.4f}',
                val=f'{val_acc:.1f}%',
                best=f'{best_val_acc:.1f}%',
                eta=f'{remaining:.0f}m',
                new='✓' if new_best else '',
            )

            if save_dir and (epoch + 1) % 5 == 0:
                torch.save({
                    'epoch':                epoch,
                    'model_state_dict':     model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                }, str(resume_path))

        epoch_bar.close()
        if best_state is not None:
            model.load_state_dict(best_state)
        model = model.to(device)

    print('\n  Per-task evaluation (final model):')
    task_names = ['Tomato'] + [t for t, _ in LEAFNET_TASKS]
    task_accs: Dict[str, float] = {}
    all_test_by_task: Dict[str, List] = {}

    # Split test_data by task
    for name in task_names:
        class_ids = set(task_class_ids.get(name, []))
        task_samples = [(p, l) for p, l in test_data if l in class_ids]
        all_test_by_task[name] = task_samples

    for name in task_names:
        acc = _evaluate(model, all_test_by_task[name], device, batch_size)
        task_accs[name] = round(acc, 3)
        print(f'    {name:20s}: {acc:.2f}%')

    avg_acc = sum(task_accs.values()) / len(task_accs)
    overall_acc = _evaluate(model, test_data, device, batch_size)
    print(f'\n  Avg Task Acc: {avg_acc:.2f}%')
    print(f'  Overall Acc:  {overall_acc:.2f}%')
    print(f'  Val Acc Best: {best_val_acc:.2f}%')

    # Save final checkpoint
    if save_dir:
        final_ckpt = save_dir / 'joint_final.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'n_classes':        n_classes,
            'task_class_ids':   task_class_ids,
            'le_state':         {'class_to_idx': le.class_to_idx},
            'seed':             seed,
            'run_id':           run_id,
            'best_val_acc':     best_val_acc,
        }, str(final_ckpt))
        print(f'  Checkpoint saved: {final_ckpt}')

    elapsed_total = (time.time() - t_start) / 60
    result = {
        'method':       'joint_leafnet',
        'run_id':       run_id,
        'seed':         seed,
        'n_epochs':     n_epochs,
        'freeze_backbone': freeze_backbone,
        'avg_acc':      round(avg_acc, 3),
        'overall_acc':  round(overall_acc, 3),
        'best_val_acc': round(best_val_acc, 3),
        # BWT = 0 by definition (no sequential training)
        'bwt':          0.0,
        'avg_forgetting': 0.0,
        'accuracy':     task_accs,
        'task_names':   task_names,
        'task_class_ids': {k: v for k, v in task_class_ids.items()},
        'n_classes':    n_classes,
        'elapsed_min':  round(elapsed_total, 1),
    }
    return result
