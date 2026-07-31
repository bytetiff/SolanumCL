
from __future__ import annotations

import sys
import time
import random as _rnd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import TomatoConvNeXt, expand_classifier_head, get_task_classes_mask

from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_ROOT, CKPT_S1, LEAFNET_TASKS,
    DTYPE, TRAIN_TF, TEST_TF,
    _FlatDataset, _scan_leafnet_prefix, _assign_labels, _stratified_split,
    evaluate_cil, _load_stage1_test_accuracy,
)

TOMATO_PREFIX    = ['Tomato__']
N_EPOCHS_PER_TASK = 10
N_STAGE1_CLASSES  = 11


def _load_backbone(device: str, imagenet_only: bool = False) -> TomatoConvNeXt:
    if imagenet_only:
        model = TomatoConvNeXt(num_classes=N_STAGE1_CLASSES, pretrained=True)
        print('[ImageNet] Loaded pretrained ConvNeXt-Tiny (no Stage-1)')
    else:
        model = TomatoConvNeXt(num_classes=N_STAGE1_CLASSES, pretrained=False)
        ckpt_candidates = sorted(CKPT_S1.glob('best_*.pth')) if CKPT_S1.exists() else []
        if ckpt_candidates:
            ckpt  = torch.load(str(ckpt_candidates[-1]), map_location='cpu', weights_only=False)
            state = ckpt.get('model_state_dict', ckpt)
            ms    = model.state_dict()
            model.load_state_dict(
                {k: v for k, v in state.items() if k in ms and v.shape == ms[k].shape},
                strict=False,
            )
    model = model.to(device)
    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=_opt, dtype=DTYPE)
        del _opt
    model.model.convnext.requires_grad_(False)
    return model


# Training

def _train_task(
    model: TomatoConvNeXt,
    train_data: List,
    task_class_ids: List[int],
    n_classes_total: int,
    device: str,
    n_epochs: int,
    batch_size: int,
    lr: float,
    task_name: str,
    run_id: int,
) -> None:
    loader = DataLoader(
        _FlatDataset(train_data, TRAIN_TF),
        batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False,
    )
    mask = get_task_classes_mask(n_classes_total, task_class_ids, device=device)

    optimizer = torch.optim.AdamW(
        model.model.classifier.parameters(), lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    epoch_bar = tqdm(range(n_epochs),
                     desc=f'  [{run_id}] {task_name}',
                     unit='ep', leave=False)
    for epoch in epoch_bar:
        model.train()
        model.model.convnext.eval()  # BN stats frozen
        total_loss = 0.0
        n_batches  = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                logits = model(imgs)
                # Masked CE: mask out classes outside current task
                masked_logits = logits.clone()
                masked_logits[:, ~mask] = float('-inf')
                loss = F.cross_entropy(masked_logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches  += 1
        scheduler.step()
        epoch_bar.set_postfix(loss=f'{total_loss/max(n_batches,1):.4f}')
    epoch_bar.close()


def run_naiveft_leafnet(
    run_id: int = 1,
    seed: int = 42,
    n_epochs: int = N_EPOCHS_PER_TASK,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = 'xpu',
    save_dir: Optional[Path] = None,
    resume: bool = False,
    imagenet_only: bool = False,
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)

    if save_dir:
        save_dir = Path(save_dir) / f'run_{run_id:02d}'
        save_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    le      = IncrementalLabelEncoder(normalize=False)

    tomato_raw    = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_cls    = sorted({c for _, c in tomato_raw})
    le.fit_new(tomato_cls)
    tomato_data   = _assign_labels(tomato_raw, le)
    _, _, tomato_test = _stratified_split(tomato_data, seed=seed)

    model = _load_backbone(device, imagenet_only=imagenet_only)

    # R-matrix: R[i][j] = accuracy on task i evaluated after training task j
    all_task_names: List[str] = ['Tomato']
    all_test_data:  Dict[int, List] = {0: tomato_test}

    T = 1 + len(LEAFNET_TASKS)
    R = [[None] * T for _ in range(T)]

    if imagenet_only:
        tomato_train, _, _ = _stratified_split(tomato_data, seed=seed)
        tomato_class_ids   = le.task_class_ids[0]
        print(f'  [ImageNet] Training Tomato head ({n_epochs} epochs)...')
        _train_task(
            model, tomato_train, tomato_class_ids,
            n_classes_total=len(tomato_cls),
            device=device, n_epochs=n_epochs,
            batch_size=batch_size, lr=lr,
            task_name='Tomato', run_id=run_id,
        )
        r00 = evaluate_cil(model, tomato_test, device, batch_size)
        print(f'  R[0][0] (Tomato, ImageNet backbone): {r00:.2f}%')
    else:
        r00 = _load_stage1_test_accuracy(CKPT_S1)
        print(f'  R[0][0] (Tomato @ Stage-1): {r00:.2f}%')
    R[0][0] = round(r00, 3)

    task_times: Dict[str, float] = {}
    plasticity: Dict[str, float] = {}

    for task_idx, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        t_task = time.time()
        j      = task_idx + 1  # column in R

        raw         = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_cls    = sorted({c for _, c in raw})
        new_ids     = le.fit_new(task_cls)
        labeled     = _assign_labels(raw, le)
        tr, va, te  = _stratified_split(labeled, seed=seed)

        all_task_names.append(task_name)
        all_test_data[j] = te

        n_new = len(new_ids)
        if n_new > 0:
            expand_classifier_head(model, n_new)

        n_total = le.num_classes
        task_ids = [le.transform(c) for c in task_cls]

        print(f'\n[Run {run_id}] Task {j}/{len(LEAFNET_TASKS)}: {task_name}  '
              f'(n_new={n_new}, total={n_total})')
        print(f'  train={len(tr)}, test={len(te)}')

        _train_task(model, tr, task_ids, n_total,
                    device, n_epochs, batch_size, lr, task_name, run_id)

        # Plasticity: accuracy on current task right after training
        acc_now = evaluate_cil(model, te, device, batch_size)
        plasticity[task_name] = round(acc_now, 3)
        R[j][j] = acc_now

        # Evaluate all previous tasks
        for i in range(j):
            t_name = all_task_names[i]
            acc_i  = evaluate_cil(model, all_test_data[i], device, batch_size)
            R[i][j] = acc_i
            print(f'  R[{i}][{j}] ({t_name}): {acc_i:.2f}%')

        task_times[task_name] = round(time.time() - t_task, 1)

    T_done = len(all_task_names)

    # Final accuracy (diagonal last column)
    accuracy: Dict[str, float] = {}
    for i, name in enumerate(all_task_names):
        accuracy[name] = round(R[i][T_done - 1], 3)

    avg_acc = sum(accuracy.values()) / len(accuracy)

    # BWT = mean(R[i][T-1] - R[i][i]) for i < T-1
    bwt_vals = [R[i][T_done - 1] - R[i][i]
                for i in range(T_done - 1)
                if R[i][T_done - 1] is not None and R[i][i] is not None]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    # Forgetting = mean(max(R[i][i..T-2]) - R[i][T-1]) for i < T-1
    forgetting: Dict[str, float] = {}
    for i in range(T_done - 1):
        name    = all_task_names[i]
        peak    = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final   = R[i][T_done - 1]
        forgetting[name] = round(max(0.0, peak - final), 3)
    avg_forgetting = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0

    elapsed = time.time() - t_start
    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:.2f}%  Forgetting={avg_forgetting:.2f}%')

    return {
        'method':              'naiveft_leafnet',
        'run_id':              run_id,
        'seed':                seed,
        'n_epochs_per_task':   n_epochs,
        'device':              device,
        'elapsed_s':           round(elapsed, 1),
        'accuracy':            accuracy,
        'avg_acc':             round(avg_acc, 3),
        'bwt':                 round(bwt, 3),
        'forgetting':          forgetting,
        'avg_forgetting':      round(avg_forgetting, 3),
        'plasticity_per_task': plasticity,
        'training_time_per_task': task_times,
        'num_classes':         le.num_classes,
        'task_names':          all_task_names,
        'R_matrix':            R,
    }
