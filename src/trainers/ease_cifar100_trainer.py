"""Seq-CIFAR-100 class-incremental trainer for EASE-style adapters."""

from __future__ import annotations

import random as _rnd
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'mammoth_integration'))

from ease_convnext import TaskAdapterSet, register_adapter_hooks, remove_hooks
from src.data.cifar100_cil import CIFAR100_ROOT, get_cifar100_tasks
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.fecam_leafnet_trainer import _load_backbone
from src.trainers.sgfr_leafnet_trainer import DTYPE

ADAPT_STAGES = (2, 3)
BOTTLENECK = 64
FEAT_DIM = 768


@torch.no_grad()
def _extract_features_with_adapter(
    model: object,
    adapter_set: TaskAdapterSet,
    dataset,
    device: str,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    adapter_set.to(device)
    hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    adapter_set.eval()
    feats, labels = [], []
    try:
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                out = model.model.convnext(pixel_values=imgs)
            feats.append(out.pooler_output.float().cpu())
            labels.append(lbls.cpu())
    finally:
        remove_hooks(hooks)
        adapter_set.to('cpu')
    return torch.cat(feats), torch.cat(labels)


def _compute_prototypes(
    model: object,
    adapter_set: TaskAdapterSet,
    dataset,
    class_ids: List[int],
    device: str,
    batch_size: int,
) -> Dict[int, torch.Tensor]:
    feats, labels = _extract_features_with_adapter(
        model, adapter_set, dataset, device, batch_size,
    )
    by_class: Dict[int, List[torch.Tensor]] = defaultdict(list)
    for feat, label in zip(feats, labels.tolist()):
        by_class[int(label)].append(feat)

    prototypes: Dict[int, torch.Tensor] = {}
    for class_id in class_ids:
        if by_class[class_id]:
            prototypes[class_id] = F.normalize(torch.stack(by_class[class_id]).mean(0), dim=0)
    return prototypes


def _train_task_ease(
    model: object,
    adapter_set: TaskAdapterSet,
    dataset,
    class_ids: List[int],
    n_epochs: int,
    batch_size: int,
    lr: float,
    device: str,
) -> None:
    adapter_set.to(device)
    task_head = nn.Linear(FEAT_DIM, len(class_ids)).to(device)
    nn.init.xavier_uniform_(task_head.weight)
    nn.init.zeros_(task_head.bias)

    id_to_local = {class_id: i for i, class_id in enumerate(sorted(class_ids))}
    optimizer = torch.optim.AdamW(
        list(adapter_set.parameters()) + list(task_head.parameters()),
        lr=lr,
        weight_decay=0.01,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(n_epochs, 1), eta_min=1e-6,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)

    try:
        for epoch in range(1, n_epochs + 1):
            model.eval()
            adapter_set.train()
            task_head.train()
            total_loss = 0.0
            correct = 0
            total = 0
            for imgs, labels in loader:
                imgs = imgs.to(device)
                local_labels = torch.tensor(
                    [id_to_local[int(y)] for y in labels.tolist()],
                    dtype=torch.long,
                    device=device,
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                    out = model.model.convnext(pixel_values=imgs)
                    logits = task_head(out.pooler_output.float())
                    loss = F.cross_entropy(logits, local_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(adapter_set.parameters()) + list(task_head.parameters()), 1.0,
                )
                optimizer.step()

                total_loss += loss.item()
                preds = logits.detach().argmax(dim=1)
                correct += (preds == local_labels).sum().item()
                total += local_labels.numel()

            scheduler.step()
            if epoch % 5 == 0 or epoch == n_epochs:
                acc = 100.0 * correct / max(total, 1)
                print(
                    f'  Epoch {epoch:3d}/{n_epochs}  '
                    f'loss={total_loss / max(len(loader), 1):.4f}  acc={acc:.1f}%'
                )
    finally:
        remove_hooks(hooks)
        del task_head

    adapter_set.eval()
    adapter_set.to('cpu')


@torch.no_grad()
def _evaluate_ease_c100(
    model: object,
    dataset,
    adapter_sets: List[TaskAdapterSet],
    task_prototypes: List[Dict[int, torch.Tensor]],
    device: str,
    batch_size: int,
) -> float:
    if len(dataset) == 0:
        return 0.0

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    proto_data = []
    for prototypes in task_prototypes:
        class_ids = sorted(prototypes.keys())
        proto_matrix = torch.stack([prototypes[c] for c in class_ids]).float()
        proto_data.append((class_ids, proto_matrix))

    correct = 0
    total = 0
    model.eval()
    for imgs, labels in loader:
        batch_size_now = imgs.shape[0]
        batch_best_sims = torch.full((batch_size_now,), float('-inf'))
        batch_preds = torch.zeros(batch_size_now, dtype=torch.long)

        for adapter_set, (class_ids, proto_matrix) in zip(adapter_sets, proto_data):
            adapter_set.to(device)
            hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)
            try:
                imgs_dev = imgs.to(device)
                with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                    out = model.model.convnext(pixel_values=imgs_dev)
                feats = F.normalize(out.pooler_output.float(), dim=1).cpu()
            finally:
                remove_hooks(hooks)
                adapter_set.to('cpu')

            sims = feats @ proto_matrix.T
            best_sims, best_idx = sims.max(dim=1)
            best_classes = torch.tensor([class_ids[i] for i in best_idx.tolist()])
            mask = best_sims > batch_best_sims
            batch_best_sims[mask] = best_sims[mask]
            batch_preds[mask] = best_classes[mask]

        correct += (batch_preds == labels).sum().item()
        total += labels.numel()

    return 100.0 * correct / max(total, 1)


def run_ease_cifar100(
    run_id: int = 1,
    seed: int = 42,
    n_epochs: int = 10,
    batch_size: int = 64,
    lr: float = 3e-4,
    bottleneck: int = BOTTLENECK,
    device: str = 'xpu',
    n_tasks: int = 10,
    save_dir: Optional[Path] = None,
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)

    t_start = time.time()
    tasks = get_cifar100_tasks(CIFAR100_ROOT, n_tasks=n_tasks)
    le = IncrementalLabelEncoder(normalize=False)
    model = _load_backbone(device, imagenet_only=True)

    T = n_tasks
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    all_test_ds: Dict[int, object] = {}
    task_names: List[str] = []
    adapter_sets: List[TaskAdapterSet] = []
    task_prototypes: List[Dict[int, torch.Tensor]] = []
    plasticity: Dict[str, float] = {}
    task_times: Dict[str, float] = {}

    for j, task in enumerate(tasks):
        t_task = time.time()
        name = f'task_{j:02d}'
        task_names.append(name)
        all_test_ds[j] = task['test_ds']

        le.fit_new(task['class_names'])
        adapter = TaskAdapterSet(ADAPT_STAGES, bottleneck_dim=bottleneck)

        print(
            f'\n[Run {run_id}] Task {j + 1}/{T}: '
            f'classes {task["class_ids"][0]}-{task["class_ids"][-1]}  '
            f'adapter_params={adapter.n_params():,}'
        )

        _train_task_ease(
            model=model,
            adapter_set=adapter,
            dataset=task['train_ds'],
            class_ids=task['class_ids'],
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
        )
        prototypes = _compute_prototypes(
            model, adapter, task['train_ds'], task['class_ids'], device, batch_size,
        )
        print(f'  Prototypes: {len(prototypes)} classes')
        adapter_sets.append(adapter)
        task_prototypes.append(prototypes)

        for i in range(j + 1):
            acc_i = _evaluate_ease_c100(
                model, all_test_ds[i], adapter_sets, task_prototypes, device, batch_size,
            )
            R[i][j] = round(acc_i, 3)
            print(f'  R[{i}][{j}] ({task_names[i]}): {acc_i:.2f}%')
        plasticity[name] = R[j][j]
        task_times[name] = round(time.time() - t_task, 1)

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

    adapter_per_task = adapter_sets[0].n_params() if adapter_sets else 0
    adapter_total = adapter_per_task * len(adapter_sets)
    adapter_mb = round(adapter_total * 2 / 1e6, 3)

    elapsed = time.time() - t_start
    print(f'\n[Run {run_id}] Done in {elapsed / 60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  FM={avg_fm:.2f}%')
    print(f'  Adapters: {adapter_total:,} params ({adapter_mb} MB)')

    return {
        'method': 'ease_cifar100',
        'run_id': run_id,
        'seed': seed,
        'n_tasks': n_tasks,
        'n_epochs': n_epochs,
        'lr': lr,
        'bottleneck': bottleneck,
        'device': device,
        'elapsed_s': round(elapsed, 1),
        'accuracy': accuracy,
        'avg_acc': round(avg_acc, 5),
        'bwt': round(bwt, 3),
        'forgetting': forgetting,
        'avg_forgetting': round(avg_fm, 3),
        'plasticity_per_task': plasticity,
        'training_time_per_task': task_times,
        'adapter_params_per_task': adapter_per_task,
        'adapter_total_params': adapter_total,
        'adapter_mb': adapter_mb,
        'n_adapters': len(adapter_sets),
        'num_classes': le.num_classes,
        'task_names': task_names,
        'R_matrix': R,
    }
