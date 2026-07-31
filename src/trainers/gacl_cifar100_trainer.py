"""Seq-CIFAR-100 class-incremental trainer for GACL."""

from __future__ import annotations

import random as _rnd
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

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
from src.trainers.fecam_cifar100_trainer import _extract_features_c100
from src.trainers.fecam_leafnet_trainer import _load_backbone
from src.trainers.gacl_leafnet_trainer import AnalyticClassifier, FEAT_DIM, RIDGE_LAMBDA


def make_gacl_cifar100_protocol(
    *,
    n_tasks: int,
    batch_size: int,
    device: str,
    ridge: float = RIDGE_LAMBDA,
) -> dict:
    task_raw_class_ids = make_cifar100_class_splits(
        n_tasks=n_tasks,
        total_classes=N_CLASSES,
        class_order='sequential',
        class_order_seed=None,
    )
    dense_label_map = make_cifar100_dense_label_map(task_raw_class_ids)
    task_class_ids = [
        [dense_label_map[int(class_id)] for class_id in split]
        for split in task_raw_class_ids
    ]
    return {
        'method': 'gacl_cifar100',
        'dataset': 'cifar100',
        'dataset_root': str(CIFAR100_ROOT),
        'task_order': 'sequential_fine_labels',
        'class_order': 'sequential',
        'class_order_seed': None,
        'n_tasks': n_tasks,
        'classes_per_task': len(task_class_ids[0]),
        'class_count_total': N_CLASSES,
        'task_class_ids': task_class_ids,
        'task_raw_class_ids': task_raw_class_ids,
        'label_mode': 'dense_by_task_order',
        'backbone': 'convnext_tiny',
        'pretraining': 'imagenet1k',
        'feature_dim': FEAT_DIM,
        'feature_extractor': 'frozen',
        'classifier': 'gacl_analytic_ridge',
        'ridge': ridge,
        'batch_size': batch_size,
        'device': device,
        'calibrate_diagonal': False,
        'calibration_status': 'not_applicable_no_replay_examples',
    }


@torch.no_grad()
def _evaluate_gacl_c100(
    clf: AnalyticClassifier,
    model: object,
    dataset,
    device: str,
    batch_size: int = 128,
    allowed_class_ids: Optional[List[int]] = None,
) -> float:
    if len(dataset) == 0:
        return 0.0
    feats, labels = _extract_features_c100(model, dataset, device, batch_size)
    logits = clf.predict(feats)
    if allowed_class_ids is not None:
        valid = [
            int(class_id)
            for class_id in allowed_class_ids
            if 0 <= int(class_id) < logits.shape[1]
        ]
        if not valid:
            raise ValueError('no GACL classes remain after applying allowed_class_ids')
        masked_logits = torch.full_like(logits, float('-inf'))
        class_idx = torch.tensor(valid, dtype=torch.long, device=logits.device)
        masked_logits[:, class_idx] = logits[:, class_idx]
        logits = masked_logits
    preds = logits.argmax(dim=1)
    return 100.0 * (preds == labels).float().mean().item()


def run_gacl_cifar100(
    run_id: int = 1,
    seed: int = 42,
    ridge: float = RIDGE_LAMBDA,
    batch_size: int = 128,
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
    clf = AnalyticClassifier(feat_dim=FEAT_DIM, n_classes=first_n, ridge=ridge)

    T = n_tasks
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    all_test_ds: Dict[int, object] = {}
    task_names: List[str] = []
    task_class_ids_seen: List[List[int]] = []
    task_raw_class_ids_seen: List[List[int]] = []
    task_train_counts: Dict[str, int] = {}
    task_test_counts: Dict[str, int] = {}
    masked_diagonal: Dict[str, float] = {}
    diagonal_gap: Dict[str, float] = {}
    plasticity: Dict[str, float] = {}
    task_times: Dict[str, float] = {}

    for j, task in enumerate(tasks):
        t_task = time.time()
        name = f'task_{j:02d}'
        task_names.append(name)
        all_test_ds[j] = task['test_ds']
        task_class_ids = [int(class_id) for class_id in task['class_ids']]
        task_raw_class_ids = [
            int(class_id) for class_id in task.get('raw_class_ids', task_class_ids)
        ]
        task_class_ids_seen.append(task_class_ids)
        task_raw_class_ids_seen.append(task_raw_class_ids)
        task_train_counts[name] = len(task['train_ds'])
        task_test_counts[name] = len(task['test_ds'])

        le.fit_new(task['class_names'])
        n_new = len(task['class_ids'])
        if j > 0:
            clf.expand(n_new)

        print(
            f'\n[Run {run_id}] Task {j + 1}/{T}: '
            f'classes {task["class_ids"][0]}-{task["class_ids"][-1]}  '
            f'n_classes_total={clf.n_classes}'
        )

        feats, labels = _extract_features_c100(model, task['train_ds'], device, batch_size)
        print(f'  Features: {tuple(feats.shape)}')
        clf.update(feats, labels)
        clf.solve()
        del feats, labels

        acc_now = _evaluate_gacl_c100(clf, model, task['test_ds'], device, batch_size)
        plasticity[name] = round(acc_now, 3)
        R[j][j] = round(acc_now, 3)
        masked_now = _evaluate_gacl_c100(
            clf,
            model,
            task['test_ds'],
            device,
            batch_size,
            allowed_class_ids=task_class_ids,
        )
        masked_diagonal[name] = round(masked_now, 3)
        diagonal_gap[name] = round(masked_now - acc_now, 3)
        print(
            f'  R[{j}][{j}]: {acc_now:.2f}%  '
            f'masked={masked_now:.2f}%  gap={masked_now - acc_now:.2f} pp'
        )

        for i in range(j):
            acc_i = _evaluate_gacl_c100(clf, model, all_test_ds[i], device, batch_size)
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
    gap_vals = list(diagonal_gap.values())
    mean_gap = sum(gap_vals) / len(gap_vals) if gap_vals else 0.0

    elapsed = time.time() - t_start
    print(f'\n[Run {run_id}] Done in {elapsed / 60:.1f} min')
    print(
        f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  '
        f'FM={avg_fm:.2f}%  gap={mean_gap:.2f} pp'
    )

    return {
        'method': 'gacl_cifar100',
        'run_id': run_id,
        'seed': seed,
        'dataset': 'cifar100',
        'backbone': 'convnext_tiny',
        'pretraining': 'imagenet1k',
        'feature_extractor': 'frozen',
        'classifier': 'gacl_analytic_ridge',
        'n_tasks': n_tasks,
        'ridge': ridge,
        'device': device,
        'elapsed_s': round(elapsed, 1),
        'accuracy': accuracy,
        'avg_acc': round(avg_acc, 5),
        'bwt': round(bwt, 3),
        'forgetting': forgetting,
        'avg_forgetting': round(avg_fm, 3),
        'masked_diagonal': masked_diagonal,
        'diagonal_gap': diagonal_gap,
        'mean_diagonal_gap': round(mean_gap, 5),
        'D': None,
        'BWT_cal': None,
        'net_crossing': None,
        'calibration_status': 'not_applicable_no_replay_examples',
        'plasticity_per_task': plasticity,
        'training_time_per_task': task_times,
        'buffer_mb': clf.buffer_mb,
        'clf_params': clf.R.numel() + clf.Q.numel(),
        'num_classes': clf.n_classes,
        'task_names': task_names,
        'task_class_ids': task_class_ids_seen,
        'task_raw_class_ids': task_raw_class_ids_seen,
        'task_train_counts': task_train_counts,
        'task_test_counts': task_test_counts,
        'R_matrix': R,
    }
