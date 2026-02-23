"""
Stage 3 Combined: Fine-tuning на PlantVillage + PlantDoc + TomatoVillage.

Объединяет все три датасета для максимальной generalization и предотвращения
catastrophic forgetting через replay/rehearsal подход.

Usage:
    python train_stage3_combined.py
    python train_stage3_combined.py --eval-only
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from src.data import (
    UnifiedLabelEncoder,
    TomatoDataset,
    create_transforms
)
from src.models import create_model
from src.trainers import Trainer
from src.evaluators import Evaluator
from src.utils import load_config, create_scheduler_with_warmup
from src.utils.masked_loss import MaskedCrossEntropyLoss, MaskedFocalLoss


def set_seed(seed: int):
    """Устанавливает random seed для воспроизводимости"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


class SimpleDataset(Dataset):
    """Простой датасет из списка путей и меток"""
    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def main(config_path: str, eval_only: bool = False):
    """
    Главная функция обучения Stage 3 Combined.

    Args:
        config_path: Путь к конфигурационному файлу
        eval_only: Если True, пропустить обучение и только оценить модель
    """
    print("="*60)
    print("STAGE 3 COMBINED: PLANTVILLAGE + PLANTDOC + TOMATOVILLAGE")
    print("="*60)
    print(f"\n[OK] Загрузка конфигурации: {config_path}")
    cfg = load_config(config_path)

    set_seed(cfg['seed'])
    print(f"[OK] Random seed установлен: {cfg['seed']}")

    device = cfg['device']
    if device == "xpu":
        if not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
            print("[WARNING] XPU недоступен! Переключаемся на CPU")
            device = "cpu"
    print(f"[OK] Устройство: {device}")

    # 1. ЗАГРУЗКА UNIFIED LABEL ENCODER
    print("\n" + "="*60)
    print("ШАГ 1: ЗАГРУЗКА UNIFIED LABEL ENCODER")
    print("="*60)

    label_encoder = UnifiedLabelEncoder()
    encoder_path = Path("checkpoints/stage1/label_encoder.json")
    label_encoder.load(encoder_path)

    # 2. СОЗДАНИЕ ОБЪЕДИНЕННОГО ДАТАСЕТА
    print("\n" + "="*60)
    print("ШАГ 2: СОЗДАНИЕ ОБЪЕДИНЕННОГО ДАТАСЕТА")
    print("="*60)

    # Трансформации
    train_transform = create_transforms(
        image_size=cfg['data']['image_size'],
        is_training=True,
        use_augmentation=cfg['data']['use_augmentation']
    )

    val_transform = create_transforms(
        image_size=cfg['data']['image_size'],
        is_training=False
    )

    # PlantVillage (полный датасет)
    plantvillage_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['plantvillage_dir']),
        label_encoder=label_encoder,
        transform=None
    )

    # PlantDoc (train + test)
    plantdoc_train_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['plantdoc_dir']) / "train",
        label_encoder=label_encoder,
        transform=None
    )

    plantdoc_test_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['plantdoc_dir']) / "test",
        label_encoder=label_encoder,
        transform=None
    )

    # TomatoVillage (train + val + test)
    tomatovillage_train_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['tomatovillage_dir']) / "train",
        label_encoder=label_encoder,
        transform=None
    )

    tomatovillage_val_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['tomatovillage_dir']) / "val",
        label_encoder=label_encoder,
        transform=None
    )

    tomatovillage_test_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['tomatovillage_dir']) / "test",
        label_encoder=label_encoder,
        transform=None
    )

    print(f"[OK] PlantVillage: {len(plantvillage_dataset)} изображений")
    print(f"[OK] PlantDoc Train: {len(plantdoc_train_dataset)} изображений")
    print(f"[OK] PlantDoc Test: {len(plantdoc_test_dataset)} изображений")
    print(f"[OK] TomatoVillage Train: {len(tomatovillage_train_dataset)} изображений")
    print(f"[OK] TomatoVillage Val: {len(tomatovillage_val_dataset)} изображений")
    print(f"[OK] TomatoVillage Test: {len(tomatovillage_test_dataset)} изображений")

    # Объединяем все данные
    all_images = []
    all_labels = []

    # PlantVillage
    for sample in plantvillage_dataset.samples:
        all_images.append(sample['path'])
        all_labels.append(sample['label'])

    # PlantDoc train
    for sample in plantdoc_train_dataset.samples:
        all_images.append(sample['path'])
        all_labels.append(sample['label'])

    # PlantDoc test
    for sample in plantdoc_test_dataset.samples:
        all_images.append(sample['path'])
        all_labels.append(sample['label'])

    # TomatoVillage train
    for sample in tomatovillage_train_dataset.samples:
        all_images.append(sample['path'])
        all_labels.append(sample['label'])

    # TomatoVillage val
    for sample in tomatovillage_val_dataset.samples:
        all_images.append(sample['path'])
        all_labels.append(sample['label'])

    # TomatoVillage test
    for sample in tomatovillage_test_dataset.samples:
        all_images.append(sample['path'])
        all_labels.append(sample['label'])

    print(f"\n[OK] Объединенный датасет: {len(all_images)} изображений")

    # Создаем train/val/test split (70/15/15)
    train_ratio = cfg['data']['train_ratio']
    val_ratio = cfg['data']['val_ratio']
    test_ratio = cfg['data']['test_ratio']

    # Стратифицированный split
    train_val_imgs, test_imgs, train_val_labels, test_labels = train_test_split(
        all_images, all_labels,
        test_size=test_ratio,
        random_state=cfg['seed'],
        stratify=all_labels
    )

    val_size = val_ratio / (train_ratio + val_ratio)
    train_imgs, val_imgs, train_labels, val_labels = train_test_split(
        train_val_imgs, train_val_labels,
        test_size=val_size,
        random_state=cfg['seed'],
        stratify=train_val_labels
    )

    print(f"\n[OK] Split создан:")
    print(f"  - Train: {len(train_imgs)} ({len(train_imgs)/len(all_images)*100:.1f}%)")
    print(f"  - Val: {len(val_imgs)} ({len(val_imgs)/len(all_images)*100:.1f}%)")
    print(f"  - Test: {len(test_imgs)} ({len(test_imgs)/len(all_images)*100:.1f}%)")

    # Получаем уникальные классы
    unique_classes = list(set(all_labels))
    print(f"\n[OK] Уникальных классов в объединенном датасете: {len(unique_classes)}")

    # Создаем датасеты с трансформациями
    train_dataset = SimpleDataset(train_imgs, train_labels, train_transform)
    val_dataset = SimpleDataset(val_imgs, val_labels, val_transform)
    test_dataset = SimpleDataset(test_imgs, test_labels, val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        num_workers=cfg['dataloader']['num_workers'],
        pin_memory=cfg['dataloader']['pin_memory']
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=cfg['dataloader']['num_workers'],
        pin_memory=cfg['dataloader']['pin_memory']
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=cfg['dataloader']['num_workers'],
        pin_memory=cfg['dataloader']['pin_memory']
    )

    # 3. ЗАГРУЗКА МОДЕЛИ ИЗ STAGE 2 PD-ONLY (цепочка: PV → PD → PV+PD+TV)
    print("\n" + "="*60)
    print("ШАГ 3: ЗАГРУЗКА МОДЕЛИ ИЗ STAGE 2 PD-ONLY")
    print("="*60)

    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,
        drop_path_rate=cfg['model']['drop_path_rate'],
        device=device
    )

    # Загружаем веса из Stage 2 PD-only
    stage2_checkpoint = torch.load(
        cfg['model']['pretrained_checkpoint'],
        map_location=device
    )
    model.load_state_dict(stage2_checkpoint['model_state_dict'])
    print(f"[OK] Модель загружена из: {cfg['model']['pretrained_checkpoint']}")
    print(f"  - Epoch Stage 2 PD-only: {stage2_checkpoint['epoch']}")

    # 4. СОЗДАНИЕ CRITERION
    print("\n" + "="*60)
    print("ШАГ 4: НАСТРОЙКА ОБУЧЕНИЯ")
    print("="*60)

    # Class mask для объединенного датасета
    class_names_combined = [label_encoder.idx_to_class[i] for i in unique_classes]
    class_mask = label_encoder.get_dataset_mask(class_names_combined)
    class_mask = class_mask.to(device)

    print(f"[OK] Class mask создана:")
    print(f"  - Всего классов в модели: {label_encoder.num_classes}")
    print(f"  - Активных классов: {class_mask.sum().item()}")

    # Веса классов
    if cfg['training']['criterion']['use_class_weights']:
        from collections import Counter
        class_counts_dict = Counter(train_labels)

        # Конвертируем в формат {class_name: count}
        class_counts = {}
        for cls_idx, count in class_counts_dict.items():
            class_name = label_encoder.idx_to_class[cls_idx]
            class_counts[class_name] = count

        class_weights = label_encoder.get_class_weights(
            class_counts,
            method=cfg['training']['criterion']['weight_method']
        )
        class_weights = class_weights.to(device)
        class_weights = class_weights * class_mask.float()
        print(f"[OK] Class weights вычислены")
    else:
        class_weights = None

    _loss_cfg = cfg['training']['criterion']
    if _loss_cfg.get('name', 'CrossEntropyLoss') == 'FocalLoss':
        criterion = MaskedFocalLoss(
            class_mask=class_mask,
            gamma=_loss_cfg.get('focal_gamma', 2.0),
            weight=class_weights,
            label_smoothing=_loss_cfg['label_smoothing']
        ).to(device)
    else:
        criterion = MaskedCrossEntropyLoss(
            class_mask=class_mask,
            weight=class_weights,
            label_smoothing=_loss_cfg['label_smoothing']
        ).to(device)

    # 5. ОПТИМИЗАТОР И SCHEDULER
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg['training']['optimizer']['lr'],
        weight_decay=cfg['training']['optimizer']['weight_decay'],
        betas=cfg['training']['optimizer']['betas']
    )

    scheduler = create_scheduler_with_warmup(
        optimizer,
        num_epochs=cfg['training']['num_epochs'],
        warmup_epochs=cfg['training']['scheduler']['warmup_epochs'],
        min_lr=cfg['training']['scheduler']['min_lr']
    )

    print(f"[OK] Optimizer: {cfg['training']['optimizer']['name']}")
    print(f"[OK] Learning Rate: {cfg['training']['optimizer']['lr']}")

    amp_dtype = torch.bfloat16 if cfg['training']['amp_dtype'] == 'bfloat16' else torch.float16

    # 6. СОЗДАНИЕ TRAINER
    if not eval_only:
        print("\n" + "="*60)
        print("ШАГ 5: ИНИЦИАЛИЗАЦИЯ TRAINER")
        print("="*60)

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            use_amp=cfg['training']['use_amp'],
            amp_dtype=amp_dtype,
            use_ipex=cfg['ipex']['enabled'],
            grad_clip_norm=cfg['training']['grad_clip_norm'],
            checkpoint_dir=cfg['checkpoints']['save_dir'],
            log_dir=cfg['logging']['tensorboard_dir'],
            experiment_name=cfg['experiment_name']
        )

    # 7. ОБУЧЕНИЕ
    if not eval_only:
        print("\n" + "="*60)
        print("ШАГ 6: ЗАПУСК ОБУЧЕНИЯ")
        print("="*60)

        history = trainer.train(
            num_epochs=cfg['training']['num_epochs'],
            save_best_only=cfg['validation']['save_best_only']
        )
    else:
        print("\n" + "="*60)
        print("ШАГ 6: ОБУЧЕНИЕ ПРОПУЩЕНО (--eval-only)")
        print("="*60)

    # 8. ОЦЕНКА НА TEST SET
    print("\n" + "="*60)
    print("ШАГ 7: ФИНАЛЬНАЯ ОЦЕНКА НА TEST SET")
    print("="*60)

    # Загружаем лучшую модель
    best_checkpoint_path = Path(cfg['checkpoints']['save_dir']) / f"{cfg['experiment_name']}_best.pth"
    if best_checkpoint_path.exists():
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[OK] Загружена лучшая модель (epoch {checkpoint['epoch']})")

    evaluator = Evaluator(
        model=model,
        device=device,
        class_names=list(label_encoder.class_to_idx.keys())
    )

    test_metrics = evaluator.evaluate_and_save(
        test_loader,
        save_dir=Path(cfg['metrics']['confusion_matrix_dir']),
        dataset_name="test_combined",
        use_amp=cfg['training']['use_amp'],
        amp_dtype=amp_dtype
    )

    # Финальный вывод
    print("\n" + "="*60)
    print("STAGE 3 COMBINED ЗАВЕРШЕН УСПЕШНО!")
    print("="*60)
    print(f"\nЛучшая модель сохранена: {best_checkpoint_path}")
    print(f"Логи: {cfg['logging']['tensorboard_dir']}")
    print(f"Test метрики: {test_metrics}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 3 Combined: PlantVillage + PlantDoc + TomatoVillage')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/stage3_combined.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Skip training and only evaluate the model'
    )

    args = parser.parse_args()

    main(args.config, eval_only=args.eval_only)
