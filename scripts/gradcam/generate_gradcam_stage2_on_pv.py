"""
Grad-CAM: Stage 2 (PD-only) модель — оценка на PlantVillage test set.

Визуализирует, куда смотрит модель ПОСЛЕ дообучения на PlantDoc,
на изображениях PlantVillage. Сравнение с generate_gradcam_stage1.py
позволяет напрямую увидеть catastrophic forgetting.

Генерирует:
  1. gradcam_grid.pdf     — сводная сетка (строки=классы, ячейки=GradCAM overlay)
  2. gradcam_detailed.pdf — детальный PDF (страница на класс: original + overlay)

Запуск:
    python generate_gradcam_stage2_on_pv.py
    python generate_gradcam_stage2_on_pv.py --samples-per-class 4 --out-dir reports/gradcam_stage2_on_pv
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
from src.models import create_model
from src.utils.gradcam import GradCAM


# ─── Short class name mapping ─────────────────────────────────────────────────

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


def short(name: str) -> str:
    return SHORT.get(name, name)


# ─── Image helpers ────────────────────────────────────────────────────────────

def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Inverse ImageNet normalisation → HWC uint8 [0, 255]."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img  = (tensor.cpu().float() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def make_overlay(original: np.ndarray, cam: np.ndarray,
                 alpha: float = 0.45) -> np.ndarray:
    h, w  = original.shape[:2]
    cam_r = cv2.resize(cam.astype(np.float32), (w, h))
    heat  = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
    heat  = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blend = heat.astype(np.float32) * alpha + original.astype(np.float32) * (1 - alpha)
    return np.clip(blend, 0, 255).astype(np.uint8)


# ─── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def collect_test_records(loader: DataLoader, model: torch.nn.Module,
                         device: torch.device) -> list:
    records = []
    for images, labels in tqdm(loader, desc='Inference (PV test via Stage2-PD model)'):
        images = images.to(device)
        probs  = F.softmax(model(images).float(), dim=1)
        confs, preds = probs.max(dim=1)
        for img_t, lbl, pred, conf in zip(
                images.cpu(), labels, preds.cpu(), confs.cpu()):
            records.append({
                'image_tensor': img_t,
                'original_img': denormalize(img_t),
                'true_idx':     lbl.item(),
                'pred_idx':     pred.item(),
                'confidence':   conf.item(),
                'correct':      lbl.item() == pred.item(),
            })
    return records


# ─── GradCAM ─────────────────────────────────────────────────────────────────

def _cam_for_record(record: dict, gradcam: GradCAM, device: torch.device):
    img_t = record['image_tensor'].unsqueeze(0).to(device)
    with torch.enable_grad():
        cam = gradcam.generate_cam(img_t, target_class=record['true_idx'])
    return cam, make_overlay(record['original_img'], cam)


def compute_gradcams(selected: dict, gradcam: GradCAM,
                     device: torch.device) -> None:
    for cls_idx, recs in tqdm(selected.items(), desc='GradCAM by class'):
        for rec in recs:
            cam, overlay = _cam_for_record(rec, gradcam, device)
            rec['cam']     = cam
            rec['overlay'] = overlay


# ─── Plot 1: summary grid ─────────────────────────────────────────────────────

def plot_summary_grid(selected: dict, class_names: list,
                      out_path: Path, samples_per_class: int) -> None:
    classes = sorted(selected.keys())
    n_cls   = len(classes)
    n_cols  = samples_per_class

    cell_in = 2.3
    lpad_in = 1.9

    fig, axes = plt.subplots(
        n_cls, n_cols,
        figsize=(lpad_in + n_cols * cell_in, n_cls * cell_in),
    )
    if n_cls  == 1: axes = axes.reshape(1, -1)
    if n_cols == 1: axes = axes.reshape(-1, 1)

    for row_i, cls_idx in enumerate(classes):
        recs     = selected[cls_idx]
        cls_name = short(class_names[cls_idx])

        for col_i in range(n_cols):
            ax = axes[row_i, col_i]
            if col_i < len(recs):
                rec  = recs[col_i]
                ax.imshow(rec['overlay'])
                mark = '' if rec['correct'] else '  \u2717'
                ax.set_title(f"{rec['confidence'] * 100:.1f}%{mark}",
                             fontsize=8.5, pad=2)
            ax.axis('off')
            if col_i == 0:
                ax.set_ylabel(cls_name, fontsize=9, rotation=0,
                              labelpad=65, va='center', ha='right')

    fig.suptitle(
        'Grad-CAM  —  Stage 2 (PD-only) модель  ×  PlantVillage test set\n'
        'Catastrophic Forgetting: активации для true class после дообучения на PlantDoc',
        fontsize=10.5, fontweight='bold', y=1.005,
    )
    plt.tight_layout(rect=[0.13, 0, 1, 1])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight', format='pdf')
    plt.close()
    print(f'[OK] Summary grid: {out_path}')


# ─── Plot 2: detailed per-class PDF ──────────────────────────────────────────

def plot_detailed_pdf(selected: dict, class_names: list,
                      out_path: Path, samples_per_class: int) -> None:
    classes = sorted(selected.keys())

    with PdfPages(out_path) as pdf:
        info = pdf.infodict()
        info['Title']   = 'Grad-CAM Stage2-PD on PlantVillage (Forgetting)'
        info['Subject'] = 'Catastrophic Forgetting visualization – ConvNeXt-Tiny'

        for cls_idx in classes:
            recs     = selected[cls_idx][:samples_per_class]
            n        = len(recs)
            cls_name = short(class_names[cls_idx])

            fig, axes = plt.subplots(2, n, figsize=(n * 2.9 + 0.5, 6.4))
            if n == 1:
                axes = axes.reshape(2, 1)

            for col_i, rec in enumerate(recs):
                ax_o = axes[0, col_i]
                ax_o.imshow(rec['original_img'])
                ax_o.set_title(f"conf {rec['confidence'] * 100:.1f}%", fontsize=9)
                ax_o.axis('off')

                ax_g = axes[1, col_i]
                ax_g.imshow(rec['overlay'])
                pred_name = short(class_names[rec['pred_idx']])
                color = 'green' if rec['correct'] else 'crimson'
                ax_g.set_title(f"pred: {pred_name}", fontsize=9, color=color)
                ax_g.axis('off')

            axes[0, 0].set_ylabel('Original',  fontsize=10, rotation=90, va='center')
            axes[1, 0].set_ylabel('Grad-CAM',  fontsize=10, rotation=90, va='center')

            n_correct = sum(r['correct'] for r in recs)
            fig.suptitle(
                f'Class: {cls_name}  [{n_correct}/{n} correct]\n'
                'Stage 2 PD-only  ×  PlantVillage — forgetting visualization',
                fontsize=12, fontweight='bold',
            )
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()

    print(f'[OK] Detailed PDF: {out_path}')


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Grad-CAM: Stage2-PD model on PlantVillage (forgetting)')
    parser.add_argument(
        '--checkpoint',
        default='checkpoints/stage2/stage2_plantdoc_best.pth',
        help='Stage 2 PD-only checkpoint')
    parser.add_argument(
        '--samples-per-class', type=int, default=4,
        help='Примеров на класс (default: 4)')
    parser.add_argument(
        '--out-dir', default='reports/gradcam_stage2_on_pv')
    parser.add_argument(
        '--prefer-errors', action='store_true',
        help='Предпочитать ошибочно классифицированные примеры (для анализа forgetting)')
    parser.add_argument(
        '--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = (torch.device('xpu') if torch.xpu.is_available()
              else torch.device('cpu'))
    print(f'Device: {device}')
    print(f'Checkpoint: {args.checkpoint}')

    # ── Label encoder ──────────────────────────────────────────────────────────
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    class_names = [label_encoder.idx_to_class[i]
                   for i in range(label_encoder.num_classes)]

    # ── PlantVillage test split (seed=42, 70/15/15 — идентично Stage 1) ───────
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

    # ── Модель Stage 2 PD-only ─────────────────────────────────────────────────
    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,
        device=device,
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Model loaded (epoch {ckpt['epoch']})")

    # ── Inference ──────────────────────────────────────────────────────────────
    records   = collect_test_records(loader, model, device)
    n_correct = sum(r['correct'] for r in records)
    n_total   = len(records)
    print(f'\nPV accuracy (Stage2-PD model): '
          f'{n_correct}/{n_total} = {n_correct/n_total*100:.2f}%')
    print(f'Ошибок (forgetting): {n_total - n_correct}')

    # ── Выборка на класс ───────────────────────────────────────────────────────
    by_class = defaultdict(list)
    for r in records:
        by_class[r['true_idx']].append(r)

    rng      = random.Random(args.seed)
    selected = {}

    for cls_idx, recs in sorted(by_class.items()):
        correct   = [r for r in recs if r['correct']]
        incorrect = [r for r in recs if not r['correct']]

        if args.prefer_errors:
            # Показываем ошибки в приоритете — полезно для анализа forgetting
            pool    = rng.sample(incorrect, min(args.samples_per_class, len(incorrect)))
            deficit = args.samples_per_class - len(pool)
            if deficit > 0 and correct:
                pool += rng.sample(correct, min(deficit, len(correct)))
        else:
            # Стандартный режим: сначала correct, дополняем errors
            pool    = rng.sample(correct, min(args.samples_per_class, len(correct)))
            deficit = args.samples_per_class - len(pool)
            if deficit > 0 and incorrect:
                pool += rng.sample(incorrect, min(deficit, len(incorrect)))

        if pool:
            selected[cls_idx] = pool

    total_cams = sum(len(v) for v in selected.values())
    print(f'GradCAM targets: {total_cams} images '
          f'({len(selected)} classes × up to {args.samples_per_class})')

    # ── GradCAM ────────────────────────────────────────────────────────────────
    gradcam = GradCAM(model)
    compute_gradcams(selected, gradcam, device)

    # ── Вывод ─────────────────────────────────────────────────────────────────
    plot_summary_grid(
        selected, class_names,
        out_dir / 'gradcam_grid.pdf',
        args.samples_per_class,
    )
    plot_detailed_pdf(
        selected, class_names,
        out_dir / 'gradcam_detailed.pdf',
        args.samples_per_class,
    )

    print(f'\nAll GradCAM outputs saved to: {out_dir}')


if __name__ == '__main__':
    main()
