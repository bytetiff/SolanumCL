"""
Stage 2: Fine-tuning на PlantDoc датасете.

Загружает модель из Stage 1 и fine-tune на PlantDoc
для изучения новых условий (реальные полевые фото).

Usage:
    python train_stage2.py
    python train_stage2.py --config configs/stage2_plantdoc.yaml
    python train_stage2.py --eval-only  # Только evaluation
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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


def main(config_path: str, eval_only: bool = False):
    """
    Главная функция обучения Stage 2.

    Args:
        config_path: Путь к конфигурационному файлу
        eval_only: Если True, пропустить обучение и только оценить модель
    """
    print("="*60)
    print("STAGE 2: FINE-TUNING НА PLANTDOC")
    print("="*60)
    print(f"\n📋 Загрузка конфигурации: {config_path}")
    cfg = load_config(config_path)

    set_seed(cfg['seed'])
    print(f"✓ Random seed установлен: {cfg['seed']}")

    device = cfg['device']
    if device == "xpu":
        if not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
            print("⚠️  XPU недоступен! Переключаемся на CPU")
            device = "cpu"
    print(f"✓ Устройство: {device}")

    # 1. ЗАГРУЗКА UNIFIED LABEL ENCODER
    print("\n" + "="*60)
    print("ШАГ 1: ЗАГРУЗКА UNIFIED LABEL ENCODER")
    print("="*60)

    label_encoder = UnifiedLabelEncoder()
    encoder_path = Path("checkpoints/stage1/label_encoder.json")
    label_encoder.load(encoder_path)

    # 2. СОЗДАНИЕ ДАТАСЕТОВ
    print("\n" + "="*60)
    print("ШАГ 2: ЗАГРУЗКА PLANTDOC ДАТАСЕТА")
    print("="*60)

    train_transform = create_transforms(
        image_size=cfg['data']['image_size'],
        is_training=True,
        use_augmentation=cfg['data']['use_augmentation']
    )

    val_transform = create_transforms(
        image_size=cfg['data']['image_size'],
        is_training=False
    )

    # PlantDoc уже разделен на train/test
    train_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['plantdoc_dir']) / "train",
        label_encoder=label_encoder,
        transform=train_transform
    )

    val_dataset = TomatoDataset(
        root_dir=Path(cfg['data']['plantdoc_dir']) / "test",
        label_encoder=label_encoder,
        transform=val_transform
    )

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

    # 3. ЗАГРУЗКА МОДЕЛИ ИЗ STAGE 1
    print("\n" + "="*60)
    print("ШАГ 3: ЗАГРУЗКА МОДЕЛИ ИЗ STAGE 1")
    print("="*60)

    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,  # Загружаем из checkpoint
        drop_path_rate=cfg['model']['drop_path_rate'],
        device=device
    )

    # Загружаем веса из Stage 1
    stage1_checkpoint = torch.load(
        cfg['model']['pretrained_checkpoint'],
        map_location=device
    )
    model.load_state_dict(stage1_checkpoint['model_state_dict'])
    print(f"✓ Модель загружена из: {cfg['model']['pretrained_checkpoint']}")
    print(f"  - Epoch Stage 1: {stage1_checkpoint['epoch']}")

    # 4. СОЗДАНИЕ CRITERION С МАСКОЙ ДЛЯ PLANTDOC
    print("\n" + "="*60)
    print("ШАГ 4: НАСТРОЙКА ОБУЧЕНИЯ")
    print("="*60)

    # Получаем маску классов для PlantDoc
    plantdoc_classes = train_dataset.classes
    class_mask = label_encoder.get_dataset_mask(plantdoc_classes)
    class_mask = class_mask.to(device)

    print(f"✓ Class mask создана:")
    print(f"  - Всего классов в модели: {label_encoder.num_classes}")
    print(f"  - Классов в PlantDoc: {class_mask.sum().item()}")
    print(f"  - Маскированных классов: {label_encoder.num_classes - class_mask.sum().item()}")

    # Веса классов
    if cfg['training']['criterion']['use_class_weights']:
        class_counts = train_dataset.get_class_counts()
        class_weights = label_encoder.get_class_weights(
            class_counts,
            method=cfg['training']['criterion']['weight_method']
        )
        class_weights = class_weights.to(device)  # Сначала на device
        class_weights = class_weights * class_mask.float()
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
    print(f"✓ Learning Rate: {cfg['training']['optimizer']['lr']} (меньше чем Stage 1)")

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
        print("ШАГ 6: ЗАПУСК FINE-TUNING")
        print("="*60)

        history = trainer.train(
            num_epochs=cfg['training']['num_epochs'],
            save_best_only=cfg['validation']['save_best_only']
        )
    else:
        print("\n" + "="*60)
        print("ШАГ 6: ОБУЧЕНИЕ ПРОПУЩЕНО (--eval-only)")
        print("="*60)

    # 8. ОЦЕНКА НА VALIDATION SET
    print("\n" + "="*60)
    print("ШАГ 7: ФИНАЛЬНАЯ ОЦЕНКА")
    print("="*60)

    # Загружаем лучшую модель
    best_checkpoint_path = Path(cfg['checkpoints']['save_dir']) / f"{cfg['experiment_name']}_best.pth"
    if best_checkpoint_path.exists():
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Загружена лучшая модель (epoch {checkpoint['epoch']})")

    evaluator = Evaluator(
        model=model,
        device=device,
        class_names=list(label_encoder.class_to_idx.keys())
    )

    val_metrics = evaluator.evaluate_and_save(
        val_loader,
        save_dir=Path(cfg['metrics']['confusion_matrix_dir']),
        dataset_name="val_plantdoc",
        use_amp=cfg['training']['use_amp'],
        amp_dtype=amp_dtype
    )

    # Финальный вывод
    print("\n" + "="*60)
    print("STAGE 2 ЗАВЕРШЕН УСПЕШНО!")
    print("="*60)
    print(f"\nЛучшая модель сохранена: {best_checkpoint_path}")
    print(f"Логи: {cfg['logging']['tensorboard_dir']}")
    print(f"Метрики валидации: {val_metrics}\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 2: Fine-tuning on PlantDoc')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/stage2_plantdoc.yaml',
        help='Path to config file'
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Skip training and only evaluate the model'
    )

    args = parser.parse_args()

    main(args.config, eval_only=args.eval_only)
