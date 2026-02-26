"""
Mammoth-совместимый датасет для трёх датасетов томатных болезней.

Структура задач (class-incremental + domain shift):
    Task 1 — PlantVillage:   10 классов (базовые)
    Task 2 — PlantDoc:        0 новых классов (domain shift PV → PD)
    Task 3 — TomatoVillage:   5 новых классов (+ 3 общих с PV)

Всего уникальных классов: 15

УСТАНОВКА: скопировать этот файл в mammoth/datasets/seq_tomato.py
    cp mammoth_integration/seq_tomato.py mammoth/datasets/seq_tomato.py
и добавить в mammoth/datasets/__init__.py:
    from .seq_tomato import SequentialTomato
"""

import sys
import os
from pathlib import Path
from typing import Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# Добавляем корень нашего проекта в sys.path (для импорта src/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.label_encoder import UnifiedLabelEncoder
from src.data.tomato_dataset import TomatoDataset, train_val_test_split

# ── Пути к данным ─────────────────────────────────────────────────────────────
RAW_DATA = _PROJECT_ROOT / 'src' / 'data' / 'raw'
PV_ROOT  = RAW_DATA / 'plantvillage'
PD_ROOT  = RAW_DATA / 'plantdoc'
TV_ROOT  = RAW_DATA / 'Tomato-Village'
LE_PATH  = _PROJECT_ROOT / 'checkpoints' / 'stage1' / 'label_encoder.json'

# ── Нормализация ImageNet ─────────────────────────────────────────────────────
_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.1, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

TEST_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


# ══════════════════════════════════════════════════════════════════════════════
# Вспомогательный Dataset с фиксированными global-индексами
# ══════════════════════════════════════════════════════════════════════════════
class _FlatDataset(Dataset):
    """
    Плоский dataset из списка (path, global_label).
    Возвращает (image_tensor, global_label, task_id).
    """
    def __init__(self, samples, transform, task_id: int):
        self.samples   = samples    # [(path_str, global_label_int)]
        self.transform = transform
        self.task_id   = task_id

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label, self.task_id


# ══════════════════════════════════════════════════════════════════════════════
# Загрузчик данных
# ══════════════════════════════════════════════════════════════════════════════
def _load_label_encoder() -> UnifiedLabelEncoder:
    le = UnifiedLabelEncoder()
    if LE_PATH.exists():
        le.load(LE_PATH)
    else:
        raise FileNotFoundError(
            f"Label encoder не найден: {LE_PATH}\n"
            "Сначала обучите Stage 1 (python scripts/train/train_stage1.py)"
        )
    return le


def _collect_pv(le: UnifiedLabelEncoder, split: str, seed: int = 42):
    """Собрать PlantVillage samples для split='train'/'val'/'test'."""
    ds = TomatoDataset(PV_ROOT, le, transform=None)
    train_ds, val_ds, test_ds = train_val_test_split(ds, 0.70, 0.15, 0.15, seed=seed)
    chosen = {'train': train_ds, 'val': val_ds, 'test': test_ds}[split]

    samples = []
    for idx in chosen.indices:
        s = ds.samples[idx]
        samples.append((s['path'], s['label']))
    return samples


def _collect_pd(le: UnifiedLabelEncoder, split: str):
    """Собрать PlantDoc samples для split='train'/'test'."""
    folder = PD_ROOT / split
    ds = TomatoDataset(folder, le, transform=None)

    samples = []
    for s in ds.samples:
        samples.append((s['path'], s['label']))
    return samples


def _collect_tv(le: UnifiedLabelEncoder, split: str):
    """Собрать TomatoVillage samples для split='train'/'val'/'test'."""
    folder = TV_ROOT / split
    ds = TomatoDataset(folder, le, transform=None)

    samples = []
    for s in ds.samples:
        samples.append((s['path'], s['label']))
    return samples


# ══════════════════════════════════════════════════════════════════════════════
# Mammoth ContinualDataset adapter
# (если Mammoth не установлен — работает как standalone)
# ══════════════════════════════════════════════════════════════════════════════
try:
    from datasets.utils.continual_dataset import ContinualDataset
    _HAS_MAMMOTH = True
except ImportError:
    # Заглушка для использования вне Mammoth
    class ContinualDataset:
        pass
    _HAS_MAMMOTH = False


class SequentialTomato(ContinualDataset):
    """
    Три датасета томатных болезней в режиме Sequential CL.

    Задачи:
        0 — PlantVillage  (10 классов, 0..9)
        1 — PlantDoc      (9 классов, domain shift, индексы из PV)
        2 — TomatoVillage (8 классов: 3 общих + 5 новых, 10..14)

    N_CLASSES = 15 (фиксированная голова, как в нашем проекте)
    """

    NAME    = 'seq-tomato'
    SETTING = 'class-il'

    # Для Mammoth: число классов на задачу (используется для роста головы).
    # Task 0: 10, Task 1: 0 новых (но Mammoth требует >0, ставим 1 для совместимости),
    # Task 2: 5 новых. Для методов с фиксированной головой это не критично.
    N_CLASSES_PER_TASK = 10   # переопределяется в get_n_classes_per_task()
    N_TASKS            = 3
    N_CLASSES          = 15
    SIZE               = (224, 224)

    # TASK_CLASSES computed dynamically in __init__ from actual sample labels
    # (cannot hardcode because label encoder assigns non-contiguous indices)
    TASK_CLASSES = None

    def __init__(self, args=None):
        self._le          = _load_label_encoder()
        self._current_task = 0
        self.args         = args

        # Кеш samples
        self._train_samples = {
            0: _collect_pv(self._le, 'train'),
            1: _collect_pd(self._le, 'train'),
            2: _collect_tv(self._le, 'train'),
        }
        self._test_samples = {
            0: _collect_pv(self._le, 'test'),
            1: _collect_pd(self._le, 'test'),
            2: _collect_tv(self._le, 'test'),
        }

        # Compute TASK_CLASSES from actual labels in training data
        self.TASK_CLASSES = {
            t: sorted(set(label for _, label in self._train_samples[t]))
            for t in range(3)
        }

        batch_size = getattr(args, 'batch_size', 32) if args else 32
        self._batch_size  = batch_size

        print(f"[SequentialTomato] Загружено:")
        for t in range(3):
            n_tr = len(self._train_samples[t])
            n_te = len(self._test_samples[t])
            print(f"  Task {t}: train={n_tr}  test={n_te}  classes={self.TASK_CLASSES[t]}")

    # ── Mammoth API ──────────────────────────────────────────────────────────
    def get_data_loaders(self) -> Tuple[DataLoader, DataLoader]:
        """Возвращает (train_loader, test_loader) для текущей задачи."""
        t = self._current_task
        train_ds = _FlatDataset(self._train_samples[t], TRAIN_TRANSFORM, t)
        test_ds  = _FlatDataset(self._test_samples[t],  TEST_TRANSFORM,  t)

        train_loader = DataLoader(train_ds, batch_size=self._batch_size,
                                  shuffle=True,  num_workers=0, pin_memory=False)
        test_loader  = DataLoader(test_ds,  batch_size=self._batch_size,
                                  shuffle=False, num_workers=0, pin_memory=False)

        self._current_task += 1
        return train_loader, test_loader

    def get_joint_loader(self) -> DataLoader:
        """Объединённый loader для Joint Training (верхняя граница)."""
        all_samples = (self._train_samples[0] +
                       self._train_samples[1] +
                       self._train_samples[2])
        ds = _FlatDataset(all_samples, TRAIN_TRANSFORM, task_id=-1)
        return DataLoader(ds, batch_size=self._batch_size,
                          shuffle=True, num_workers=0, pin_memory=False)

    def get_test_loaders(self):
        """Список test_loader для всех задач (для финальной оценки)."""
        loaders = []
        for t in range(3):
            ds = _FlatDataset(self._test_samples[t], TEST_TRANSFORM, t)
            loaders.append(DataLoader(ds, batch_size=self._batch_size,
                                      shuffle=False, num_workers=0, pin_memory=False))
        return loaders

    @staticmethod
    def get_transform():
        return TRAIN_TRANSFORM

    @staticmethod
    def get_backbone():
        return 'convnext_tiny'

    @staticmethod
    def get_loss():
        return torch.nn.CrossEntropyLoss()

    @staticmethod
    def get_normalization_transform():
        return transforms.Normalize(_MEAN, _STD)

    @staticmethod
    def get_denormalization_transform():
        return transforms.Compose([
            transforms.Normalize(
                mean=[-m/s for m, s in zip(_MEAN, _STD)],
                std=[1/s for s in _STD]
            )
        ])

    @classmethod
    def get_n_classes_per_task(cls):
        """Число НОВЫХ классов на задачу (для растущей головы)."""
        return [10, 0, 5]  # PV: 10 новых, PD: 0, TV: 5 новых

    @classmethod
    def get_n_tasks(cls):
        return cls.N_TASKS

    @classmethod
    def get_n_classes(cls):
        return cls.N_CLASSES

    @classmethod
    def get_task_names(cls):
        return ['PlantVillage', 'PlantDoc', 'TomatoVillage']

    @property
    def label_encoder(self):
        return self._le


# ══════════════════════════════════════════════════════════════════════════════
# Standalone: быстрая проверка без Mammoth
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=== Проверка SequentialTomato ===")
    ds = SequentialTomato()

    print("\n--- Task 0: PlantVillage ---")
    train_l, test_l = ds.get_data_loaders()
    imgs, labels, tids = next(iter(train_l))
    print(f"  batch: imgs={imgs.shape}, labels={labels[:8].tolist()}, tasks={tids[:8].tolist()}")

    print("\n--- Task 1: PlantDoc ---")
    train_l, test_l = ds.get_data_loaders()
    imgs, labels, tids = next(iter(train_l))
    print(f"  batch: imgs={imgs.shape}, labels={labels[:8].tolist()}, tasks={tids[:8].tolist()}")

    print("\n--- Task 2: TomatoVillage ---")
    train_l, test_l = ds.get_data_loaders()
    imgs, labels, tids = next(iter(train_l))
    print(f"  batch: imgs={imgs.shape}, labels={labels[:8].tolist()}, tasks={tids[:8].tolist()}")

    print("\n[OK] SequentialTomato работает корректно")
