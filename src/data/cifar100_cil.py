
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

try:
    from torchvision import transforms
except ModuleNotFoundError:
    transforms = None

CIFAR100_ROOT   = Path(__file__).resolve().parent.parent.parent / 'src' / 'data' / 'raw' / 'cifar-100-python'
N_TASKS         = 10
N_CLASSES       = 100

_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)

if transforms is not None:
    TRAIN_TF = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])

    TEST_TF = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
else:
    TRAIN_TF = None
    TEST_TF = None


def _require_torchvision_transforms() -> None:
    if transforms is None:
        raise ModuleNotFoundError(
            "torchvision is required to build CIFAR-100 task datasets, "
            "but is not installed in this Python environment"
        )


def _load_pickle(path: Path) -> dict:
    with open(path, 'rb') as f:
        return pickle.load(f, encoding='bytes')


def load_cifar100_raw(root: Path = CIFAR100_ROOT) -> Dict:
    """Load CIFAR-100 pickle files. Returns unified dict with numpy arrays."""
    meta  = _load_pickle(root / 'meta')
    train = _load_pickle(root / 'train')
    test  = _load_pickle(root / 'test')

    class_names = [n.decode() if isinstance(n, bytes) else n
                   for n in meta[b'fine_label_names']]

    return {
        'train_data':   np.array(train[b'data'],        dtype=np.uint8),   # [50000, 3072]
        'train_labels': np.array(train[b'fine_labels'], dtype=np.int64),   # [50000]
        'test_data':    np.array(test[b'data'],         dtype=np.uint8),   # [10000, 3072]
        'test_labels':  np.array(test[b'fine_labels'],  dtype=np.int64),   # [10000]
        'class_names':  class_names,                                        # List[str] len=100
    }


def make_cifar100_class_splits(
    n_tasks: int,
    total_classes: int = N_CLASSES,
    class_order: str = 'sequential',
    class_order_seed: int | None = None,
) -> List[List[int]]:
    """Split all CIFAR-100 fine labels into class-incremental tasks."""
    if n_tasks <= 0:
        raise ValueError(f"n_tasks must be positive, got {n_tasks}")
    if total_classes <= 0:
        raise ValueError(f"total_classes must be positive, got {total_classes}")
    if class_order not in ('sequential', 'shuffled'):
        raise ValueError(
            f"class_order must be one of: sequential, shuffled; got {class_order}"
        )
    if total_classes % n_tasks != 0:
        raise ValueError(
            f"cannot split {total_classes} CIFAR-100 classes into {n_tasks} equal tasks; "
            "choose an n_tasks value that divides 100"
        )

    classes_per_task = total_classes // n_tasks
    if class_order == 'sequential':
        ordered_classes = list(range(total_classes))
    else:
        seed = 0 if class_order_seed is None else class_order_seed
        ordered_classes = np.random.default_rng(seed).permutation(total_classes).tolist()

    return [
        ordered_classes[t * classes_per_task:(t + 1) * classes_per_task]
        for t in range(n_tasks)
    ]


def make_cifar100_dense_label_map(class_splits: List[List[int]]) -> Dict[int, int]:
    """Map raw CIFAR-100 fine labels to dense classifier ids for a task order."""
    ordered = [class_id for split in class_splits for class_id in split]
    if len(set(ordered)) != len(ordered):
        raise ValueError("class_splits contain duplicate class ids")
    return {int(raw_id): dense_id for dense_id, raw_id in enumerate(ordered)}


class CIFAR100TaskDataset(Dataset):
    """Wraps a numpy image subset with a torchvision transform pipeline."""

    def __init__(
        self,
        images:    np.ndarray,   # [N, 3072] uint8
        labels:    np.ndarray,   # [N] int64  (global class ids)
        transform,
    ):
        self.images    = images
        self.labels    = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self.images[idx].reshape(3, 32, 32).transpose(1, 2, 0)
        img = Image.fromarray(img)
        return self.transform(img), int(self.labels[idx])


def get_cifar100_tasks(
    root:             Path = CIFAR100_ROOT,
    n_tasks:          int  = N_TASKS,
    class_order:      str  = 'sequential',
    class_order_seed: int | None = None,
    label_mode:       Literal['dense', 'raw'] = 'dense',
) -> List[Dict]:
    """
    Build Seq-CIFAR-100 task list.

    Returns list of dicts, one per task:
        {
            'task_idx':        int,
            'class_ids':       List[int],   # dataset/model label ids
            'raw_class_ids':   List[int],   # original CIFAR-100 fine label ids
            'class_names':     List[str],
            'train_ds':        CIFAR100TaskDataset,
            'test_ds':         CIFAR100TaskDataset,
        }
    """
    if label_mode not in ('dense', 'raw'):
        raise ValueError(f"label_mode must be one of: dense, raw; got {label_mode}")
    _require_torchvision_transforms()
    raw = load_cifar100_raw(root)
    class_splits = make_cifar100_class_splits(
        n_tasks=n_tasks,
        total_classes=len(raw['class_names']),
        class_order=class_order,
        class_order_seed=class_order_seed,
    )
    dense_label_map = make_cifar100_dense_label_map(class_splits)
    tasks = []

    for t, raw_cls_ids in enumerate(class_splits):

        tr_mask = np.isin(raw['train_labels'], raw_cls_ids)
        te_mask = np.isin(raw['test_labels'],  raw_cls_ids)

        train_labels = raw['train_labels'][tr_mask]
        test_labels = raw['test_labels'][te_mask]
        if label_mode == 'dense':
            train_labels = np.array(
                [dense_label_map[int(label)] for label in train_labels],
                dtype=np.int64,
            )
            test_labels = np.array(
                [dense_label_map[int(label)] for label in test_labels],
                dtype=np.int64,
            )
            class_ids = [dense_label_map[int(class_id)] for class_id in raw_cls_ids]
        else:
            class_ids = list(raw_cls_ids)

        tasks.append({
            'task_idx':    t,
            'class_ids':   class_ids,
            'raw_class_ids': list(raw_cls_ids),
            'class_names': [raw['class_names'][c] for c in raw_cls_ids],
            'train_ds':    CIFAR100TaskDataset(
                               raw['train_data'][tr_mask],
                               train_labels,
                               TRAIN_TF,
                           ),
            'test_ds':     CIFAR100TaskDataset(
                               raw['test_data'][te_mask],
                               test_labels,
                               TEST_TF,
                           ),
        })

    return tasks
