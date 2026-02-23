"""
Confusion matrix + classification report:
  Stage 3 (PV→PD→TV) модель  ×  PlantVillage test set.
  Только PV классы — без TV-only классов с support=0.

Измеряет catastrophic forgetting после Stage 3.

Результаты:
  reports/confusion_matrices/stage3_on_pv/

Запуск:
    python evaluate_stage3_on_pv.py
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
from src.models import create_model


CHECKPOINT = 'checkpoints/stage3/stage3_tomatovillage_best.pth'
SAVE_DIR   = Path('reports/confusion_matrices/stage3_on_pv')

SHORT = {
    'Tomato_Bacterial_spot':                       'Bacterial Spot',
    'Tomato_Early_blight':                         'Early Blight',
    'Tomato_Late_blight':                          'Late Blight',
    'Tomato_Leaf_Miner':                           'Leaf Miner',
    'Tomato_Leaf_Mold':                            'Leaf Mold',
    'Tomato_Magnesium_Deficiency':                 'Mg Deficiency',
    'Tomato_Nitrogen_Deficiency':                  'N Deficiency',
    'Tomato_Potassium_Deficiency':                 'K Deficiency',
    'Tomato_Septoria_leaf_spot':                   'Septoria Spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite': 'Spider Mites',
    'Tomato_Spotted_Wilt_Virus':                   'Wilt Virus',
    'Tomato__Target_Spot':                         'Target Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus':       'Yellow Curl',
    'Tomato__Tomato_mosaic_virus':                 'Mosaic Virus',
    'Tomato_healthy':                              'Healthy',
}


def main():
    device = (torch.device('xpu') if torch.xpu.is_available()
              else torch.device('cpu'))
    print(f'Device: {device}')

    # ── Label encoder ──────────────────────────────────────────────────────────
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))

    # ── PlantVillage test split (seed=42, 70/15/15 — идентично Stage 1) ───────
    val_tf  = create_transforms(image_size=224, is_training=False)
    full_ds = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder,
        transform=val_tf,
    )
    _, _, test_ds = train_val_test_split(
        full_ds, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f'PlantVillage test: {len(test_ds)} изображений')

    # Индексы PV классов (raw имена папок у PV совпадают с unified именами)
    pv_class_indices = sorted(
        label_encoder.transform(c) for c in full_ds.classes
    )
    pv_class_names_full  = [label_encoder.idx_to_class[i] for i in pv_class_indices]
    pv_class_names_short = [SHORT.get(n, n) for n in pv_class_names_full]
    print(f'PlantVillage классы ({len(pv_class_indices)}): {pv_class_names_full}')

    # ── Загрузка модели Stage 3 ────────────────────────────────────────────────
    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,
        device=device,
    )
    ckpt = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Model loaded (epoch {ckpt['epoch']}): {CHECKPOINT}")

    # ── Inference ──────────────────────────────────────────────────────────────
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Inference'):
            images = images.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(images)
            preds = logits.argmax(dim=1)
            all_labels.extend(labels.numpy())
            all_preds.extend(preds.cpu().numpy())

    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)

    accuracy = (all_labels == all_preds).mean()
    print(f'\nPV test accuracy (Stage3 model): {accuracy*100:.2f}%')

    # ── Confusion matrix — только PV классы ───────────────────────────────────
    cm = confusion_matrix(all_labels, all_preds, labels=pv_class_indices)

    row_sums = cm.sum(axis=1).astype(float)
    row_sums[row_sums == 0] = 1
    cm_norm = cm.astype(float) / row_sums[:, np.newaxis]

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    n = len(pv_class_indices)
    fig, ax = plt.subplots(figsize=(max(12, n * 0.9), max(10, n * 0.8)))

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=pv_class_names_short,
        yticklabels=pv_class_names_short,
        cbar_kws={'label': 'Recall (row-normalized)'},
        ax=ax,
        vmin=0, vmax=1,
    )
    ax.set_title('Stage 3 (PV→PD→TV)  ×  PlantVillage test\n'
                 'Confusion Matrix — только PV классы (normalized)',
                 fontsize=13, fontweight='bold', pad=14)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()

    cm_path = SAVE_DIR / 'confusion_matrix_pv_via_stage3.png'
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'[OK] Confusion matrix: {cm_path}')

    # ── Classification report — только PV классы ──────────────────────────────
    report = classification_report(
        all_labels, all_preds,
        labels=pv_class_indices,
        target_names=pv_class_names_full,
        digits=5,
        zero_division=0,
    )
    report = report.replace('     micro avg', '      accuracy')
    print('\n' + report)

    report_path = SAVE_DIR / 'classification_report_pv_via_stage3.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'[OK] Classification report: {report_path}')

    print(f'\n[OK] Готово. Результаты: {SAVE_DIR}')


if __name__ == '__main__':
    main()
