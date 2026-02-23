"""
Confusion matrix + classification report:
  Stage 2 Combined (PV+PD) модель  ×  PlantVillage test  и  PlantDoc test раздельно.

Результаты:
  reports/confusion_matrices/stage2_combined_on_pv/
  reports/confusion_matrices/stage2_combined_on_pd/

Запуск:
    python evaluate_stage2c_separate.py
"""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from src.data import (
    UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
)
from src.models import create_model
from src.evaluators import Evaluator


CHECKPOINT = 'checkpoints/stage2_combined/stage2_combined_best.pth'


def load_model(ckpt_path, num_classes, device):
    model = create_model(num_classes=num_classes, pretrained=False, device=device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[OK] Model loaded (epoch {ckpt["epoch"]}): {ckpt_path}')
    return model


def main():
    device = (torch.device('xpu') if torch.xpu.is_available()
              else torch.device('cpu'))
    print(f'Device: {device}\n')

    # Label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    class_names = [label_encoder.idx_to_class[i]
                   for i in range(label_encoder.num_classes)]

    val_tf = create_transforms(image_size=224, is_training=False)

    # ── 1. PlantVillage test (seed=42, 70/15/15 — идентично Stage 1) ──────────
    print('=' * 60)
    print('PlantVillage test  ×  Stage 2 Combined')
    print('=' * 60)

    pv_full = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder,
        transform=val_tf,
    )
    _, _, pv_test = train_val_test_split(
        pv_full, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    pv_loader = DataLoader(pv_test, batch_size=32, shuffle=False, num_workers=0)
    print(f'PlantVillage test: {len(pv_test)} изображений')

    model = load_model(CHECKPOINT, label_encoder.num_classes, device)
    evaluator = Evaluator(model=model, device=device, class_names=class_names)
    evaluator.evaluate_and_save(
        pv_loader,
        save_dir=Path('reports/confusion_matrices/stage2_combined_on_pv'),
        dataset_name='pv_via_stage2c',
        use_amp=True,
        amp_dtype=torch.bfloat16,
    )

    # ── 2. PlantDoc test (официальный сплит авторов) ───────────────────────────
    print('\n' + '=' * 60)
    print('PlantDoc test  ×  Stage 2 Combined')
    print('=' * 60)

    pd_test = TomatoDataset(
        root_dir=Path('src/data/raw/plantdoc/test'),
        label_encoder=label_encoder,
        transform=val_tf,
    )
    pd_loader = DataLoader(pd_test, batch_size=32, shuffle=False, num_workers=0)
    print(f'PlantDoc test: {len(pd_test)} изображений')

    evaluator.evaluate_and_save(
        pd_loader,
        save_dir=Path('reports/confusion_matrices/stage2_combined_on_pd'),
        dataset_name='pd_via_stage2c',
        use_amp=True,
        amp_dtype=torch.bfloat16,
    )

    print('\n[OK] Готово.')
    print('  reports/confusion_matrices/stage2_combined_on_pv/')
    print('  reports/confusion_matrices/stage2_combined_on_pd/')


if __name__ == '__main__':
    main()
