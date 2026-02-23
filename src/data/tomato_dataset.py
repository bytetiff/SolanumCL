"""
Dataset для датасетов томатов (PlantVillage, PlantDoc, TomatoVillage).

Поддерживает:
- Автоматическое сканирование классов
- Train/Val/Test сплиты
- Аугментации
- Unified Label Encoding
"""

from pathlib import Path
from typing import Tuple, Optional, List, Dict, Callable
import random

import torch
from torch.utils.data import Dataset, Subset
from torchvision import transforms
from PIL import Image
import numpy as np


class TomatoDataset(Dataset):
    """
    Dataset для классификации заболеваний томатов.

    Поддерживает PlantVillage, PlantDoc и TomatoVillage форматы.
    """

    def __init__(
        self,
        root_dir: str,
        label_encoder: 'UnifiedLabelEncoder',
        transform: Optional[Callable] = None,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    ):
        """
        Args:
            root_dir: Корневая директория датасета
            label_encoder: Unified label encoder
            transform: Трансформации изображений
            extensions: Поддерживаемые расширения файлов
        """
        self.root_dir = Path(root_dir)
        self.label_encoder = label_encoder
        self.transform = transform
        self.extensions = extensions

        # Сканируем датасет
        self.samples = []
        self.classes = []
        self._scan_dataset()

    def _scan_dataset(self):
        """Сканирует датасет и собирает пути к изображениям"""
        print(f"Сканирование датасета: {self.root_dir}")

        # Ищем структуру датасета
        # Формат 1: root/class_name/image.jpg (PlantVillage)
        # Формат 2: root/train|test|val/class_name/image.jpg (PlantDoc, TomatoVillage)

        class_dirs = []

        # Проверяем наличие train/test/val папок
        has_splits = False
        for split_dir in ['train', 'test', 'val']:
            split_path = self.root_dir / split_dir
            if split_path.exists() and split_path.is_dir():
                has_splits = True
                # Ищем классы внутри split
                for cls_dir in split_path.iterdir():
                    if cls_dir.is_dir():
                        class_dirs.append(cls_dir)

        # Если нет сплитов, ищем классы напрямую в root
        if not has_splits:
            for cls_dir in self.root_dir.iterdir():
                if cls_dir.is_dir():
                    class_dirs.append(cls_dir)

        # Собираем изображения из каждого класса
        for cls_dir in class_dirs:
            class_name = cls_dir.name

            # Используем set для автоматического удаления дубликатов
            image_files = set()
            for ext in self.extensions:
                image_files.update(cls_dir.rglob(f'*{ext}'))

            for img_path in image_files:
                self.samples.append({
                    'path': str(img_path),
                    'class_name': class_name,
                    'label': None  # Будет установлено позже
                })

            if class_name not in self.classes:
                self.classes.append(class_name)

        # Устанавливаем лейблы через unified encoder
        for sample in self.samples:
            sample['label'] = self.label_encoder.transform(sample['class_name'])

        print(f"[OK] Найдено изображений: {len(self.samples)}")
        print(f"[OK] Классов: {len(self.classes)}")
        print(f"  {self.classes}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Args:
            idx: Индекс

        Returns:
            (image, label)
        """
        sample = self.samples[idx]

        # Загружаем изображение
        image = Image.open(sample['path']).convert('RGB')

        # Применяем трансформации
        if self.transform is not None:
            image = self.transform(image)

        label = sample['label']

        return image, label

    def get_class_counts(self) -> Dict[str, int]:
        """
        Возвращает количество изображений для каждого класса.

        Returns:
            Словарь {class_name: count}
        """
        counts = {}
        for sample in self.samples:
            class_name = sample['class_name']
            counts[class_name] = counts.get(class_name, 0) + 1
        return counts


def create_transforms(
    image_size: int = 224,
    is_training: bool = True,
    use_augmentation: bool = True
) -> transforms.Compose:
    """
    Создает трансформации для изображений.

    Args:
        image_size: Размер изображения
        is_training: Режим обучения или инференса
        use_augmentation: Использовать ли аугментации

    Returns:
        Compose трансформаций
    """
    if is_training and use_augmentation:
        # Тренировочные аугментации
        transform_list = [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet stats
                std=[0.229, 0.224, 0.225]
            )
        ]
    else:
        # Валидация/тест трансформации
        transform_list = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ]

    return transforms.Compose(transform_list)


def train_val_test_split(
    dataset: TomatoDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[Subset, Subset, Subset]:
    """
    Разделяет датасет на train/val/test с сохранением распределения классов.

    Args:
        dataset: Датасет для разделения
        train_ratio: Доля train
        val_ratio: Доля validation
        test_ratio: Доля test
        seed: Random seed для воспроизводимости

    Returns:
        (train_subset, val_subset, test_subset)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Сумма train_ratio + val_ratio + test_ratio должна быть равна 1.0"

    # Группируем индексы по классам для stratified split
    class_indices = {}
    for idx, sample in enumerate(dataset.samples):
        label = sample['label']
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(idx)

    train_indices = []
    val_indices = []
    test_indices = []

    random.seed(seed)
    np.random.seed(seed)

    # Разделяем каждый класс
    for label, indices in class_indices.items():
        # Перемешиваем индексы
        indices = indices.copy()
        random.shuffle(indices)

        n = len(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train:n_train + n_val])
        test_indices.extend(indices[n_train + n_val:])

    # Создаем Subsets
    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    test_subset = Subset(dataset, test_indices)

    print(f"\n[OK] Dataset split:")
    print(f"  - Train: {len(train_subset)} ({len(train_subset)/len(dataset)*100:.1f}%)")
    print(f"  - Val:   {len(val_subset)} ({len(val_subset)/len(dataset)*100:.1f}%)")
    print(f"  - Test:  {len(test_subset)} ({len(test_subset)/len(dataset)*100:.1f}%)")

    return train_subset, val_subset, test_subset
