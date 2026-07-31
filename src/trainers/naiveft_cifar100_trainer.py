"""Seq-CIFAR-100 class-incremental trainer for naive finetuning."""

from __future__ import annotations

import random as _rnd
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.cifar100_cil import CIFAR100_ROOT, get_cifar100_tasks
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.derpp_leafnet_trainer import _GrowingHead
from src.trainers.fecam_cifar100_trainer import _extract_features_c100
from src.trainers.fecam_leafnet_trainer import _load_backbone

FEAT_DIM = 768


def _train_task_naive(
    head: _GrowingHead,
    feats: torch.Tensor,
    labels: torch.Tensor,
    n_epochs: int,
    batch_size: int,
    lr: float,
    device: str,
) -> None:
    head.to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-4)
    ds = TensorDataset(feats, labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    for epoch in range(1, n_epochs + 1):
        head.train()
        total_loss = 0.0
        n_batches = 0
        for f_batch, l_batch in loader:
            f_batch = f_batch.to(device)
            l_batch = l_batch.to(device)

            logits = head(f_batch)
            loss = F.cross_entropy(logits, l_batch)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        if epoch % 5 == 0 or epoch == n_epochs:
            print(f'  Epoch {epoch:3d}/{n_epochs}  loss={total_loss / max(n_batches, 1):.4f}')

    head.eval()
    head.to('cpu')


@torch.no_grad()
def _evaluate_naive_c100(
    head: _GrowingHead,
    model: object,
    dataset,
    device: str,
    batch_size: int = 128,
) -> float:
    if len(dataset) == 0:
        return 0.0
    feats, labels = _extract_features_c100(model, dataset, device, batch_size)
    head.eval()
    head.to(device)
    preds_list = []
    for i in range(0, feats.shape[0], 256):
        logits = head(feats[i:i + 256].to(device))
        preds_list.append(logits.argmax(dim=1).cpu())
    preds = torch.cat(preds_list)
    head.to('cpu')
    return 100.0 * (preds == labels).float().mean().item()


def run_naiveft_cifar100(
    run_id: int = 1,
    seed: int = 42,
    n_epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-4,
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

    first_n = len(tasks[0]['class_ids'])
    head = _GrowingHead(feat_dim=FEAT_DIM, n_classes=first_n)

    T = n_tasks
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    all_test_ds: Dict[int, object] = {}
    task_names: List[str] = []
    plasticity: Dict[str, float] = {}
    task_times: Dict[str, float] = {}

    for j, task in enumerate(tasks):
        t_task = time.time()
        name = f'task_{j:02d}'
        task_names.append(name)
        all_test_ds[j] = task['test_ds']

        le.fit_new(task['class_names'])
        n_new = len(task['class_ids'])
        if j > 0:
            head.expand(n_new)

        print(
            f'\n[Run {run_id}] Task {j + 1}/{T}: '
            f'classes {task["class_ids"][0]}-{task["class_ids"][-1]}  '
            f'head={head.n_classes}'
        )

        feats, labels = _extract_features_c100(model, task['train_ds'], device, batch_size)
        _train_task_naive(
            head=head,
            feats=feats,
            labels=labels,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
        )
        del feats, labels

        acc_now = _evaluate_naive_c100(head, model, task['test_ds'], device, batch_size)
        plasticity[name] = round(acc_now, 3)
        R[j][j] = round(acc_now, 3)
        print(f'  R[{j}][{j}]: {acc_now:.2f}%')

        for i in range(j):
            acc_i = _evaluate_naive_c100(head, model, all_test_ds[i], device, batch_size)
            R[i][j] = round(acc_i, 3)
            print(f'  R[{i}][{j}] ({task_names[i]}): {acc_i:.2f}%')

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

    elapsed = time.time() - t_start
    print(f'\n[Run {run_id}] Done in {elapsed / 60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  FM={avg_fm:.2f}%')

    return {
        'method': 'naiveft_cifar100',
        'run_id': run_id,
        'seed': seed,
        'n_tasks': n_tasks,
        'n_epochs': n_epochs,
        'device': device,
        'elapsed_s': round(elapsed, 1),
        'accuracy': accuracy,
        'avg_acc': round(avg_acc, 5),
        'bwt': round(bwt, 3),
        'forgetting': forgetting,
        'avg_forgetting': round(avg_fm, 3),
        'plasticity_per_task': plasticity,
        'training_time_per_task': task_times,
        'num_classes': head.n_classes,
        'task_names': task_names,
        'R_matrix': R,
    }
