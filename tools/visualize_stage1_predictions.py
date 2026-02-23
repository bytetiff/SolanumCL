"""
Визуализация предсказаний модели Stage 1 (PlantVillage).

Генерирует:
1. Все ошибочно классифицированные изображения (errors grid)
2. Сетку правильных предсказаний — по N примеров на класс (correct grid)
3. Распределение уверенности модели по классам (confidence boxplot)

Запуск:
    python visualize_stage1_predictions.py
    python visualize_stage1_predictions.py --samples-per-class 4 --out-dir reports/predictions_stage1
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
from src.models import create_model


SHORT = {
    'Tomato_Bacterial_spot':                    'Bacterial Spot',
    'Tomato_Early_blight':                      'Early Blight',
    'Tomato_Late_blight':                       'Late Blight',
    'Tomato_Leaf_Miner':                        'Leaf Miner',
    'Tomato_Leaf_Mold':                         'Leaf Mold',
    'Tomato_Magnesium_Deficiency':              'Mg Deficiency',
    'Tomato_Nitrogen_Deficiency':               'N Deficiency',
    'Tomato_Potassium_Deficiency':              'K Deficiency',
    'Tomato_Septoria_leaf_spot':                'Septoria Spot',
    'Tomato_Spider_mites_Two_spotted_spider_mite': 'Spider Mites',
    'Tomato_Spotted_Wilt_Virus':                'Wilt Virus',
    'Tomato__Target_Spot':                      'Target Spot',
    'Tomato__Tomato_YellowLeaf__Curl_Virus':    'Yellow Curl',
    'Tomato__Tomato_mosaic_virus':              'Mosaic Virus',
    'Tomato_healthy':                           'Healthy',
}


def short(name):
    return SHORT.get(name, name)


def denormalize(tensor):
    """Обратная нормализация ImageNet."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def run_inference(model, loader, device, amp_dtype):
    """Собирает предсказания, уверенности и изображения для всего лоадера."""
    model.eval()
    records = []  # (image_tensor_cpu, true_idx, pred_idx, confidence)

    for images, labels in tqdm(loader, desc='Inference'):
        images = images.to(device)
        with torch.xpu.amp.autocast(enabled=True, dtype=amp_dtype):
            logits = model(images)
        probs = F.softmax(logits.float(), dim=1)
        confs, preds = probs.max(dim=1)

        for img, true, pred, conf in zip(images.cpu(), labels, preds.cpu(), confs.cpu()):
            records.append({
                'image':      img,
                'true_idx':   true.item(),
                'pred_idx':   pred.item(),
                'confidence': conf.item(),
                'correct':    true.item() == pred.item(),
            })

    return records


# ─── Визуализация 1: ошибки ──────────────────────────────────────────────────

def plot_errors(records, class_names, out_path):
    errors = [r for r in records if not r['correct']]
    if not errors:
        print('[OK] Ошибок нет — модель классифицировала все изображения верно!')
        return

    n = len(errors)
    cols = min(n, 6)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols * 2.8, rows * 3.2))
    axes = np.array(axes).reshape(-1) if n > 1 else [axes]

    for ax, r in zip(axes, errors):
        img = denormalize(r['image'])
        ax.imshow(img)
        ax.set_title(
            f"True:  {short(class_names[r['true_idx']])}\n"
            f"Pred:  {short(class_names[r['pred_idx']])} ({r['confidence']*100:.1f}%)",
            fontsize=7.5, color='red'
        )
        ax.axis('off')

    for ax in axes[n:]:
        ax.axis('off')

    fig.suptitle(f'Ошибочные предсказания Stage 1 — {n} из {len(records)}',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'[OK] Ошибки: {out_path}  ({n} изображений)')


# ─── Визуализация 2: правильные предсказания (сетка по классам) ──────────────

def plot_correct_grid(records, class_names, samples_per_class, out_path):
    from collections import defaultdict
    import random

    by_class = defaultdict(list)
    for r in records:
        if r['correct']:
            by_class[r['true_idx']].append(r)

    present_classes = sorted(by_class.keys())
    cols = samples_per_class
    rows = len(present_classes)

    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols * 2.5, rows * 2.8))
    if rows == 1:
        axes = axes.reshape(1, -1)
    if cols == 1:
        axes = axes.reshape(-1, 1)

    for row_i, cls_idx in enumerate(present_classes):
        samples = random.sample(by_class[cls_idx],
                                min(samples_per_class, len(by_class[cls_idx])))
        for col_i in range(cols):
            ax = axes[row_i, col_i]
            if col_i < len(samples):
                r = samples[col_i]
                img = denormalize(r['image'])
                ax.imshow(img)
                ax.set_title(f"{r['confidence']*100:.1f}%", fontsize=7)
                ax.axis('off')
                if col_i == 0:
                    ax.set_ylabel(short(class_names[cls_idx]),
                                  fontsize=8, rotation=0, labelpad=55, va='center')
            else:
                ax.axis('off')

    fig.suptitle(f'Правильные предсказания Stage 1 — по {samples_per_class} на класс',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'[OK] Правильные предсказания: {out_path}')


# ─── Визуализация 3: распределение уверенности по классам ────────────────────

def plot_confidence_distribution(records, class_names, out_path):
    from collections import defaultdict

    correct_conf = defaultdict(list)
    wrong_conf   = defaultdict(list)

    for r in records:
        key = class_names[r['true_idx']]
        if r['correct']:
            correct_conf[key].append(r['confidence'])
        else:
            wrong_conf[key].append(r['confidence'])

    present = sorted(correct_conf.keys(), key=lambda x: np.mean(correct_conf[x]))
    short_names = [short(c) for c in present]

    fig, ax = plt.subplots(figsize=(12, 5))

    bp = ax.boxplot(
        [correct_conf[c] for c in present],
        labels=short_names,
        patch_artist=True,
        medianprops=dict(color='black', linewidth=2),
    )
    for patch in bp['boxes']:
        patch.set_facecolor('#4CAF50')
        patch.set_alpha(0.7)

    # Точки ошибок (если есть)
    for i, c in enumerate(present, 1):
        if wrong_conf[c]:
            ax.scatter([i] * len(wrong_conf[c]), wrong_conf[c],
                       color='red', zorder=5, s=40, label='_nolegend_')

    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Уверенность (softmax)')
    ax.set_title('Распределение уверенности модели по классам (Stage 1)')
    ax.tick_params(axis='x', rotation=35)
    ax.axhline(0.99, color='gray', linestyle='--', linewidth=0.8)

    green_patch = mpatches.Patch(color='#4CAF50', alpha=0.7, label='Правильные')
    red_dot = plt.Line2D([0], [0], marker='o', color='w',
                          markerfacecolor='red', markersize=7, label='Ошибки')
    ax.legend(handles=[green_patch, red_dot], loc='lower right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'[OK] Confidence distribution: {out_path}')


# ─── Точка входа ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',  default='checkpoints/stage1/stage1_plantvillage_best.pth')
    parser.add_argument('--samples-per-class', type=int, default=3)
    parser.add_argument('--out-dir', default='reports/predictions_stage1')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    import random
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('xpu') if torch.xpu.is_available() else torch.device('cpu')
    amp_dtype = torch.bfloat16
    print(f'Устройство: {device}')

    # Label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    class_names = [label_encoder.idx_to_class[i] for i in range(label_encoder.num_classes)]

    # Датасет (test split)
    transform = create_transforms(image_size=224, is_training=False)
    full_ds = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder,
        transform=transform
    )
    _, _, test_ds = train_val_test_split(full_ds, train_ratio=0.70, val_ratio=0.15,
                                         test_ratio=0.15, seed=42)
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f'Test set: {len(test_ds)} изображений')

    # Модель
    model = create_model(num_classes=label_encoder.num_classes, pretrained=False, device=device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Загружена модель (epoch {checkpoint['epoch']})")

    import intel_extension_for_pytorch as ipex
    model.eval()
    model = ipex.optimize(model, dtype=amp_dtype)

    # Инференс
    records = run_inference(model, loader, device, amp_dtype)

    n_correct = sum(r['correct'] for r in records)
    n_total   = len(records)
    print(f'\nРезультат: {n_correct}/{n_total} = {n_correct/n_total*100:.2f}% accuracy')
    print(f'Ошибок: {n_total - n_correct}')

    # Визуализации
    plot_errors(records, class_names, out_dir / 'errors.png')
    plot_correct_grid(records, class_names, args.samples_per_class,
                      out_dir / 'correct_grid.png')
    plot_confidence_distribution(records, class_names,
                                 out_dir / 'confidence_distribution.png')

    print(f'\nВсе визуализации сохранены в: {out_dir}')


if __name__ == '__main__':
    main()
