"""
Stage 1: Обучение на PlantVillage датасете.

Базовое обучение ConvNeXt Tiny с ImageNet pretrained весами
на PlantVillage для создания базовой модели распознавания
заболеваний томатов.

Usage:
    python train_stage1.py
    python train_stage1.py --config configs/stage1_plantvillage.yaml
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Добавляем src в path
sys.path.insert(0, str(Path(__file__).parent))

from src.data import (
    UnifiedLabelEncoder,
    TomatoDataset,
    create_transforms,
    train_val_test_split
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


def main(config_path: str, eval_only: bool = False):
    """
    Главная функция обучения Stage 1.

    Args:
        config_path: Путь к конфигурационному файлу
        eval_only: Если True, пропустить обучение и только оценить модель
    """
    # Загружаем конфиг
    print("="*60)
    print("STAGE 1: ОБУЧЕНИЕ НА PLANTVILLAGE")
    print("="*60)
    print(f"\n📋 Загрузка конфигурации: {config_path}")
    cfg = load_config(config_path)

    # Устанавливаем seed
    set_seed(cfg['seed'])
    print(f"✓ Random seed установлен: {cfg['seed']}")

    # Проверяем устройство
    device = cfg['device']
    if device == "xpu":
        if not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
            print("⚠️  XPU недоступен! Переключаемся на CPU")
            device = "cpu"
    print(f"✓ Устройство: {device}")

    # 1. СОЗДАНИЕ UNIFIED LABEL ENCODER
    print("\n" + "="*60)
    print("ШАГ 1: СОЗДАНИЕ UNIFIED LABEL ENCODER")
    print("="*60)

    # Сканируем все три датасета для получения всех классов
    all_classes = []

    # PlantVillage
    plantvillage_path = Path(cfg['data']['plantvillage_dir'])
    for class_dir in plantvillage_path.iterdir():
        if class_dir.is_dir():
            all_classes.append(class_dir.name)

    # PlantDoc
    plantdoc_path = Path(cfg['data']['plantdoc_dir'])
    for split in ['train', 'test']:
        split_path = plantdoc_path / split
        if split_path.exists():
            for class_dir in split_path.iterdir():
                if class_dir.is_dir():
                    all_classes.append(class_dir.name)

    # TomatoVillage
    tomatovillage_path = Path(cfg['data']['tomatovillage_dir'])
    for split in ['train', 'val', 'test']:
        split_path = tomatovillage_path / split
        if split_path.exists():
            for class_dir in split_path.iterdir():
                if class_dir.is_dir():
                    all_classes.append(class_dir.name)

    # Создаем encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.fit(all_classes)

    # Сохраняем encoder
    encoder_path = Path("checkpoints/stage1/label_encoder.json")
    label_encoder.save(encoder_path)

    # 2. СОЗДАНИЕ ДАТАСЕТОВ
    print("\n" + "="*60)
    print("ШАГ 2: ЗАГРУЗКА PLANTVILLAGE ДАТАСЕТА")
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

    # Создаем датасет
    full_dataset = TomatoDataset(
        root_dir=cfg['data']['plantvillage_dir'],
        label_encoder=label_encoder,
        transform=train_transform  # Будем менять transform для val/test
    )

    # Разделяем на train/val/test
    train_subset, val_subset, test_subset = train_val_test_split(
        full_dataset,
        train_ratio=cfg['data']['train_ratio'],
        val_ratio=cfg['data']['val_ratio'],
        test_ratio=cfg['data']['test_ratio'],
        seed=cfg['seed']
    )

    # Меняем transforms для val/test
    # Note: Subset не поддерживает напрямую изменение transform,
    # поэтому используем wrapper
    full_dataset_val = TomatoDataset(
        root_dir=cfg['data']['plantvillage_dir'],
        label_encoder=label_encoder,
        transform=val_transform
    )

    val_subset_final = torch.utils.data.Subset(full_dataset_val, val_subset.indices)
    test_subset_final = torch.utils.data.Subset(full_dataset_val, test_subset.indices)

    # Создаем DataLoaders
    train_loader = DataLoader(
        train_subset,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        num_workers=cfg['dataloader']['num_workers'],
        pin_memory=cfg['dataloader']['pin_memory'],
        persistent_workers=cfg['dataloader']['persistent_workers']
    )

    val_loader = DataLoader(
        val_subset_final,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=cfg['dataloader']['num_workers'],
        pin_memory=cfg['dataloader']['pin_memory'],
        persistent_workers=cfg['dataloader']['persistent_workers']
    )

    test_loader = DataLoader(
        test_subset_final,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=cfg['dataloader']['num_workers'],
        pin_memory=cfg['dataloader']['pin_memory']
    )

    # 3. СОЗДАНИЕ МОДЕЛИ
    print("\n" + "="*60)
    print("ШАГ 3: СОЗДАНИЕ МОДЕЛИ")
    print("="*60)

    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=cfg['model']['pretrained'],
        drop_path_rate=cfg['model']['drop_path_rate'],
        device=device
    )

    # 4. СОЗДАНИЕ CRITERION С МАСКОЙ ДЛЯ CONTINUAL LEARNING
    print("\n" + "="*60)
    print("ШАГ 4: НАСТРОЙКА ОБУЧЕНИЯ")
    print("="*60)

    # Получаем маску классов для PlantVillage (только релевантные классы)
    plantvillage_classes = full_dataset.classes
    class_mask = label_encoder.get_dataset_mask(plantvillage_classes)
    class_mask = class_mask.to(device)

    print(f"✓ Class mask создана:")
    print(f"  - Всего классов в модели: {label_encoder.num_classes}")
    print(f"  - Классов в PlantVillage: {class_mask.sum().item()}")
    print(f"  - Маскированных классов: {label_encoder.num_classes - class_mask.sum().item()}")

    # Веса классов для балансировки (только для активных классов)
    if cfg['training']['criterion']['use_class_weights']:
        class_counts = full_dataset.get_class_counts()
        class_weights = label_encoder.get_class_weights(
            class_counts,
            method=cfg['training']['criterion']['weight_method']
        )
        # Обнуляем веса для маскированных классов
        class_weights = class_weights * class_mask.cpu().float()
        class_weights = class_weights.to(device)
        print(f"✓ Class weights вычислены (method: {cfg['training']['criterion']['weight_method']})")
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

    print(f"✓ Optimizer: {cfg['training']['optimizer']['name']}")
    print(f"✓ Scheduler: {cfg['training']['scheduler']['name']} с warmup")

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
        print(f"✓ Загружена лучшая модель (epoch {checkpoint['epoch']})")

    # Передаём полный список всех 15 классов — evaluator сам выберет нужные
    # по присутствующим в данных индексам (_last_cm_labels)
    all_class_names = [label_encoder.idx_to_class[i] for i in range(label_encoder.num_classes)]

    evaluator = Evaluator(
        model=model,
        device=device,
        class_names=all_class_names
    )

    test_metrics = evaluator.evaluate_and_save(
        test_loader,
        save_dir=Path(cfg['metrics']['confusion_matrix_dir']),
        dataset_name="test_plantvillage",
        use_amp=cfg['training']['use_amp'],
        amp_dtype=amp_dtype
    )

    # Финальный вывод
    print("\n" + "="*60)
    print("STAGE 1 ЗАВЕРШЕН УСПЕШНО!")
    print("="*60)
    print(f"\nЛучшая модель сохранена: {best_checkpoint_path}")
    print(f"Label Encoder: {encoder_path}")
    print(f"Логи: {cfg['logging']['tensorboard_dir']}")
    print(f"Метрики теста: {test_metrics}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 1: Training on PlantVillage')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/stage1_plantvillage.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Skip training and only evaluate the model'
    )

    args = parser.parse_args()

    main(args.config, eval_only=args.eval_only)
