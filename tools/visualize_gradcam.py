"""
Скрипт для визуализации Grad-CAM и сравнения этапов обучения.

Использование:
    # Визуализация для одного этапа:
    python visualize_gradcam.py --checkpoint checkpoints/stage1/stage1_plantvillage_best.pth --dataset plantvillage

    # Сравнение между этапами (для анализа catastrophic forgetting):
    python visualize_gradcam.py --compare \
        --stage1 checkpoints/stage1/stage1_plantvillage_best.pth \
        --stage2 checkpoints/stage2/stage2_plantdoc_best.pth \
        --stage3 checkpoints/stage3/stage3_tomatovillage_best.pth \
        --dataset plantvillage
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms
from src.models import create_model
from src.evaluators import GradCAMVisualizer


def visualize_single_stage(args):
    """Визуализация Grad-CAM для одного этапа."""

    print("="*60)
    print("GRAD-CAM ВИЗУАЛИЗАЦИЯ")
    print("="*60)

    # Загружаем label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path("checkpoints/stage1/label_encoder.json"))

    # Загружаем модель
    device = args.device
    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,
        device=device
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Модель загружена: {args.checkpoint}")

    # Создаем датасет
    dataset_paths = {
        'plantvillage': 'src/data/raw/plantvillage',
        'plantdoc': 'src/data/raw/plantdoc/train',
        'tomatovillage': 'src/data/raw/tomatovillage/train'
    }

    transform = create_transforms(image_size=224, is_training=False)
    dataset = TomatoDataset(
        root_dir=dataset_paths[args.dataset],
        label_encoder=label_encoder,
        transform=transform
    )

    # Берем случайные образцы
    import random
    random.seed(42)
    indices = random.sample(range(len(dataset)), min(args.num_samples, len(dataset)))
    subset = Subset(dataset, indices)

    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False)

    # Создаем визуализатор
    visualizer = GradCAMVisualizer(model, device=device)

    # Визуализируем
    save_dir = Path(args.output_dir) / f"gradcam_{args.dataset}"
    visualizer.visualize_batch(
        data_loader=loader,
        class_names=list(label_encoder.class_to_idx.keys()),
        save_dir=save_dir,
        num_samples=args.num_samples,
        dataset_name=args.dataset
    )

    print(f"✓ Визуализации сохранены: {save_dir}")


def compare_stages(args):
    """Сравнение Grad-CAM между этапами для анализа catastrophic forgetting."""

    print("="*60)
    print("СРАВНЕНИЕ GRAD-CAM МЕЖДУ ЭТАПАМИ")
    print("="*60)

    # Собираем checkpoints
    checkpoints = {}
    if args.stage1:
        checkpoints['Stage 1 (PlantVillage)'] = Path(args.stage1)
    if args.stage2:
        checkpoints['Stage 2 (PlantDoc)'] = Path(args.stage2)
    if args.stage3:
        checkpoints['Stage 3 (TomatoVillage)'] = Path(args.stage3)

    if len(checkpoints) < 2:
        print("⚠️  Нужно указать минимум 2 этапа для сравнения!")
        return

    print(f"\nЭтапы для сравнения:")
    for stage_name, ckpt_path in checkpoints.items():
        print(f"  - {stage_name}: {ckpt_path}")

    # Загружаем label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path("checkpoints/stage1/label_encoder.json"))

    # Создаем модель (будем загружать веса для каждого этапа)
    device = args.device
    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,
        device=device
    )

    # Создаем датасет (обычно используем старые данные, например PlantVillage)
    dataset_paths = {
        'plantvillage': 'src/data/raw/plantvillage',
        'plantdoc': 'src/data/raw/plantdoc/train',
        'tomatovillage': 'src/data/raw/tomatovillage/train'
    }

    transform = create_transforms(image_size=224, is_training=False)
    dataset = TomatoDataset(
        root_dir=dataset_paths[args.dataset],
        label_encoder=label_encoder,
        transform=transform
    )

    # Берем случайные образцы
    import random
    random.seed(42)
    indices = random.sample(range(len(dataset)), min(args.num_samples, len(dataset)))
    subset = Subset(dataset, indices)

    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False)

    # Создаем визуализатор
    visualizer = GradCAMVisualizer(model, device=device)

    # Сравниваем этапы
    save_dir = Path(args.output_dir) / f"gradcam_comparison_{args.dataset}"
    visualizer.compare_stages(
        model_checkpoints=checkpoints,
        data_loader=loader,
        class_names=list(label_encoder.class_to_idx.keys()),
        save_dir=save_dir,
        num_samples=args.num_samples
    )

    print(f"\n[OK] Сравнения сохранены: {save_dir}")


def main():
    parser = argparse.ArgumentParser(description='Grad-CAM Visualization')

    # Режим работы
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Сравнить несколько этапов'
    )

    # Для одного этапа
    parser.add_argument(
        '--checkpoint',
        type=str,
        help='Путь к checkpoint модели (для одного этапа)'
    )

    # Для сравнения этапов
    parser.add_argument(
        '--stage1',
        type=str,
        help='Checkpoint для Stage 1'
    )
    parser.add_argument(
        '--stage2',
        type=str,
        help='Checkpoint для Stage 2'
    )
    parser.add_argument(
        '--stage3',
        type=str,
        help='Checkpoint для Stage 3'
    )

    # Общие параметры
    parser.add_argument(
        '--dataset',
        type=str,
        default='plantvillage',
        choices=['plantvillage', 'plantdoc', 'tomatovillage'],
        help='Датасет для визуализации'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=8,
        help='Количество образцов для визуализации'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Batch size'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results/gradcam',
        help='Директория для сохранения результатов'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='xpu',
        choices=['xpu', 'cuda', 'cpu'],
        help='Устройство для вычислений'
    )

    args = parser.parse_args()

    # Проверяем устройство
    if args.device == 'xpu':
        if not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
            print("⚠️  XPU недоступен! Переключаемся на CPU")
            args.device = 'cpu'
    elif args.device == 'cuda':
        if not torch.cuda.is_available():
            print("⚠️  CUDA недоступна! Переключаемся на CPU")
            args.device = 'cpu'

    # Запускаем соответствующий режим
    if args.compare:
        compare_stages(args)
    else:
        if not args.checkpoint:
            print("❌ Ошибка: укажите --checkpoint для визуализации одного этапа")
            parser.print_help()
            return
        visualize_single_stage(args)


if __name__ == '__main__':
    main()
