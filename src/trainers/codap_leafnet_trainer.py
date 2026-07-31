"""LeafNet-CIL trainer for a ViT CODA-Prompt reference baseline."""

from __future__ import annotations

import random as _rnd
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.coda_prompt import CodaPromptedViT, current_task_mask
from src.trainers.naiveft_leafnet_trainer import TOMATO_PREFIX
from src.trainers.sgfr_leafnet_trainer import (
    DTYPE,
    LEAFNET_ROOT,
    LEAFNET_TASKS,
    TRAIN_TF,
    TEST_TF,
    _FlatDataset,
    _assign_labels,
    _scan_leafnet_prefix,
    _stratified_split,
)


def _device_autocast(device: str):
    return torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE)


def _train_task_codap_leafnet(
    model: CodaPromptedViT,
    train_data: List,
    class_ids: List[int],
    n_epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    task_name: str,
) -> None:
    loader = DataLoader(
        _FlatDataset(train_data, TRAIN_TF),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(n_epochs, 1),
        eta_min=1e-6,
    )
    mask = current_task_mask(model.num_classes, class_ids, device)

    for epoch in range(1, n_epochs + 1):
        model.train()
        model.vit.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        n_batches = 0

        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            with _device_autocast(device):
                logits, prompt_loss = model(imgs, train_prompt=True)
                masked_logits = logits.clone()
                masked_logits[:, ~mask] = float('-inf')
                loss = F.cross_entropy(masked_logits, labels) + prompt_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            preds = masked_logits.detach().argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.numel()
            n_batches += 1

        scheduler.step()
        if epoch % 5 == 0 or epoch == n_epochs:
            acc = 100.0 * correct / max(total, 1)
            print(
                f'  {task_name} epoch {epoch:3d}/{n_epochs}  '
                f'loss={total_loss / max(n_batches, 1):.4f}  acc={acc:.1f}%'
            )


@torch.no_grad()
def _evaluate_codap_leafnet(
    model: CodaPromptedViT,
    test_data: List,
    device: str,
    batch_size: int,
) -> float:
    if not test_data:
        return 0.0
    loader = DataLoader(
        _FlatDataset(test_data, TEST_TF),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model.eval()
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        with _device_autocast(device):
            logits = model(imgs, train_prompt=False)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
    return 100.0 * correct / max(total, 1)


def run_codap_leafnet(
    run_id: int = 1,
    seed: int = 42,
    n_epochs: int = 10,
    batch_size: int = 64,
    lr: float = 3e-4,
    device: str = 'xpu',
    model_name: str = 'google/vit-base-patch16-224-in21k',
    backbone_source: str = 'hf',
    pretrained: bool = True,
    local_files_only: bool = False,
    allow_random_fallback: bool = False,
    pool_size: int = 140,
    prompt_length: int = 8,
    ortho_mu: float = 0.0,
    hidden_size: int = 768,
    num_hidden_layers: int = 12,
    num_attention_heads: int = 12,
    intermediate_size: int = 3072,
    save_dir: Optional[Path] = None,
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)
    if device == 'xpu' and (not hasattr(torch, 'xpu') or not torch.xpu.is_available()):
        print('[WARN] XPU requested but unavailable; falling back to CPU')
        device = 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print('[WARN] CUDA requested but unavailable; falling back to CPU')
        device = 'cpu'

    t_start = time.time()
    le = IncrementalLabelEncoder(normalize=False)

    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_cls = sorted({cls for _, cls in tomato_raw})
    le.fit_new(tomato_cls)
    tomato_data = _assign_labels(tomato_raw, le)
    tomato_train, _, tomato_test = _stratified_split(tomato_data, seed=seed)

    task_specs = [('Tomato', TOMATO_PREFIX, tomato_train, tomato_test, tomato_cls)]
    for task_name, prefixes in LEAFNET_TASKS:
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_cls = sorted({cls for _, cls in raw})
        new_ids = le.fit_new(task_cls)
        labeled = _assign_labels(raw, le)
        train_data, _, test_data = _stratified_split(labeled, seed=seed)
        task_specs.append((task_name, prefixes, train_data, test_data, task_cls))

    n_tasks = len(task_specs)
    first_n = len(task_specs[0][4])
    model = CodaPromptedViT(
        num_classes=first_n,
        n_tasks=n_tasks,
        model_name=model_name,
        backbone_source=backbone_source,
        pretrained=pretrained,
        local_files_only=local_files_only,
        allow_random_fallback=allow_random_fallback,
        pool_size=pool_size,
        prompt_length=prompt_length,
        ortho_mu=ortho_mu,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
    ).to(device)

    R: List[List[Optional[float]]] = [[None] * n_tasks for _ in range(n_tasks)]
    all_test_data: Dict[int, List] = {}
    task_names: List[str] = []
    plasticity: Dict[str, float] = {}
    task_times: Dict[str, float] = {}

    for j, (task_name, _, train_data, test_data, task_cls) in enumerate(task_specs):
        t_task = time.time()
        task_names.append(task_name)
        all_test_data[j] = test_data
        if j > 0:
            model.expand_head(len(task_cls))
            model.to(device)
        model.begin_task(j)

        class_ids = [le.transform(cls) for cls in task_cls]
        print(
            f'\n[Run {run_id}] CODA-P LeafNet task {j + 1}/{n_tasks}: '
            f'{task_name}  n_new={len(task_cls)}  total={model.num_classes}'
        )
        print(f'  train={len(train_data)}, test={len(test_data)}')

        _train_task_codap_leafnet(
            model=model,
            train_data=train_data,
            class_ids=class_ids,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            task_name=task_name,
        )

        for i in range(j + 1):
            acc_i = _evaluate_codap_leafnet(model, all_test_data[i], device, batch_size)
            R[i][j] = round(acc_i, 3)
            print(f'  R[{i}][{j}] ({task_names[i]}): {acc_i:.2f}%')

        plasticity[task_name] = R[j][j]
        task_times[task_name] = round(time.time() - t_task, 1)

    T_done = len(task_names)
    accuracy = {task_names[i]: round(R[i][T_done - 1], 3) for i in range(T_done)}
    avg_acc = sum(accuracy.values()) / T_done

    bwt_vals = [
        R[i][T_done - 1] - R[i][i]
        for i in range(T_done - 1)
        if R[i][T_done - 1] is not None and R[i][i] is not None
    ]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    forgetting: Dict[str, float] = {}
    for i in range(T_done - 1):
        peak = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done - 1]
        forgetting[task_names[i]] = round(max(0.0, peak - final), 3)
    avg_fm = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0

    prompt_params = model.prompt_parameter_count()
    trainable_params = model.trainable_parameter_count()
    prompt_mb = round(prompt_params * 4 / 1e6, 3)
    elapsed = time.time() - t_start

    print(f'\n[Run {run_id}] Done in {elapsed / 60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  FM={avg_fm:.2f}%')
    print(f'  Prompt params: {prompt_params:,} ({prompt_mb} MB); trainable={trainable_params:,}')

    return {
        'method': 'codap_leafnet',
        'run_id': run_id,
        'seed': seed,
        'n_tasks': n_tasks,
        'n_epochs': n_epochs,
        'lr': lr,
        'device': device,
        'model_name': model_name,
        'backbone_source': backbone_source,
        'pretrained': pretrained,
        'pool_size': pool_size,
        'prompt_length': prompt_length,
        'ortho_mu': ortho_mu,
        'elapsed_s': round(elapsed, 1),
        'accuracy': accuracy,
        'avg_acc': round(avg_acc, 5),
        'bwt': round(bwt, 3),
        'forgetting': forgetting,
        'avg_forgetting': round(avg_fm, 3),
        'plasticity_per_task': plasticity,
        'training_time_per_task': task_times,
        'prompt_params': prompt_params,
        'prompt_mb': prompt_mb,
        'trainable_params': trainable_params,
        'num_classes': model.num_classes,
        'task_names': task_names,
        'R_matrix': R,
        'task_class_ids': le.task_class_ids,
        'class_to_idx': le.class_to_idx,
    }
