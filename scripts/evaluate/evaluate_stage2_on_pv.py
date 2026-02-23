"""
Confusion matrix + classification report:
  Stage 2 (PD-only) модель  ×  PlantVillage test set.

Визуализирует catastrophic forgetting в виде матрицы ошибок.
Результаты сохраняются в reports/confusion_matrices/stage2_on_pv/

Запуск:
    python evaluate_stage2_on_pv.py
"""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
from src.models import create_model
from src.evaluators import Evaluator


def main():
    device = (torch.device('xpu') if torch.xpu.is_available()
              else torch.device('cpu'))
    print(f'Device: {device}')

    # Label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    class_names = [label_encoder.idx_to_class[i]
                   for i in range(label_encoder.num_classes)]

    # PlantVillage test split — идентично Stage 1 (seed=42, 70/15/15)
    transform = create_transforms(image_size=224, is_training=False)
    full_ds   = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder,
        transform=transform,
    )
    _, _, test_ds = train_val_test_split(
        full_ds, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f'PlantVillage test: {len(test_ds)} изображений')

    # Stage 2 PD-only модель
    ckpt_path = Path('checkpoints/stage2/stage2_plantdoc_best.pth')
    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,
        device=device,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f"Model loaded (epoch {ckpt['epoch']})")

    # Оценка
    save_dir = Path('reports/confusion_matrices/stage2_on_pv')
    evaluator = Evaluator(model=model, device=device, class_names=class_names)
    evaluator.evaluate_and_save(
        loader,
        save_dir=save_dir,
        dataset_name='pv_via_stage2pd',
        use_amp=True,
        amp_dtype=torch.bfloat16,
    )
    print(f'\n[OK] Результаты: {save_dir}')


if __name__ == '__main__':
    main()
