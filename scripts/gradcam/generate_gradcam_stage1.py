"""
Grad-CAM визуализация для Stage 1 (PlantVillage).

Генерирует:
  1. gradcam_grid.pdf     — сводная сетка (строки=классы, ячейки=GradCAM overlay)
  2. gradcam_detailed.pdf — детальный PDF (страница на класс: original + overlay)

Важно: НЕ вызывает ipex.optimize() — gradient hooks несовместимы с IPEX.

Запуск:
    python generate_gradcam_stage1.py
    python generate_gradcam_stage1.py --samples-per-class 4 --out-dir reports/gradcam_stage1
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
    """Blend JET heatmap over original image. Returns HWC uint8."""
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
    """Single forward pass on the test set. Returns list of record dicts."""
    records = []
    for images, labels in tqdm(loader, desc='Inference (test set)'):
        images = images.to(device)
        probs  = F.softmax(model(images).float(), dim=1)
        confs, preds = probs.max(dim=1)
        for img_t, lbl, pred, conf in zip(
                images.cpu(), labels, preds.cpu(), confs.cpu()):
            records.append({
                'image_tensor': img_t,            # CHW float32 on CPU
                'original_img': denormalize(img_t), # HWC uint8
                'true_idx':     lbl.item(),
                'pred_idx':     pred.item(),
                'confidence':   conf.item(),
                'correct':      lbl.item() == pred.item(),
            })
    return records


# ─── GradCAM generation ───────────────────────────────────────────────────────

def _cam_for_record(record: dict, gradcam: GradCAM,
                    device: torch.device) -> np.ndarray:
    """
    Compute GradCAM for a single record.
    Returns the raw cam array [H', W'] and the blended overlay [H, W, 3] uint8.
    """
    img_t = record['image_tensor'].unsqueeze(0).to(device)
    # torch.enable_grad() is required because collect_test_records was @no_grad
    with torch.enable_grad():
        cam = gradcam.generate_cam(img_t, target_class=record['true_idx'])
    return cam, make_overlay(record['original_img'], cam)


def compute_gradcams(selected: dict, gradcam: GradCAM,
                     device: torch.device) -> None:
    """In-place: adds 'cam' and 'overlay' keys to every record in *selected*."""
    for cls_idx, recs in tqdm(selected.items(), desc='GradCAM by class'):
        for rec in recs:
            cam, overlay = _cam_for_record(rec, gradcam, device)
            rec['cam']     = cam
            rec['overlay'] = overlay


# ─── Plot 1: compact summary grid ────────────────────────────────────────────

def plot_summary_grid(selected: dict, class_names: list,
                      out_path: Path, samples_per_class: int) -> None:
    """
    Compact grid saved as vector PDF.
      rows = classes present in test set
      cols = examples per class
      cell = GradCAM overlay with confidence % title
      left = class name label
    """
    classes = sorted(selected.keys())
    n_cls   = len(classes)
    n_cols  = samples_per_class

    cell_in  = 2.3   # inches per cell
    lpad_in  = 1.9   # width reserved for row labels

    fig, axes = plt.subplots(
        n_cls, n_cols,
        figsize=(lpad_in + n_cols * cell_in, n_cls * cell_in),
    )
    # Ensure 2-D axes array
    if n_cls  == 1: axes = axes.reshape(1, -1)
    if n_cols == 1: axes = axes.reshape(-1, 1)

    for row_i, cls_idx in enumerate(classes):
        recs     = selected[cls_idx]
        cls_name = short(class_names[cls_idx])

        for col_i in range(n_cols):
            ax = axes[row_i, col_i]
            if col_i < len(recs):
                rec = recs[col_i]
                ax.imshow(rec['overlay'])
                mark = '' if rec['correct'] else '  \u2717'  # ✗ for errors
                ax.set_title(f"{rec['confidence'] * 100:.1f}%{mark}",
                             fontsize=8.5, pad=2)
            ax.axis('off')

            # Class name on the leftmost cell of each row
            if col_i == 0:
                ax.set_ylabel(
                    cls_name, fontsize=9, rotation=0,
                    labelpad=65, va='center', ha='right',
                )

    fig.suptitle(
        'Grad-CAM  —  Stage 1 PlantVillage (test set)\n'
        'Activation maps for the true class  ·  ConvNeXt-Tiny last encoder stage',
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
    """
    Multi-page PDF: one page per class.
      Row 0: original images
      Row 1: GradCAM overlays
      N columns = examples per class
    """
    classes = sorted(selected.keys())

    with PdfPages(out_path) as pdf:
        info = pdf.infodict()
        info['Title']   = 'Grad-CAM Stage 1 PlantVillage'
        info['Subject'] = 'Gradient-weighted Class Activation Maps – ConvNeXt-Tiny'

        for cls_idx in classes:
            recs     = selected[cls_idx][:samples_per_class]
            n        = len(recs)
            cls_name = short(class_names[cls_idx])

            fig, axes = plt.subplots(2, n, figsize=(n * 2.9 + 0.5, 6.4))
            if n == 1:
                axes = axes.reshape(2, 1)

            for col_i, rec in enumerate(recs):
                # ── top row: original ─────────────────────────────────────
                ax_o = axes[0, col_i]
                ax_o.imshow(rec['original_img'])
                ax_o.set_title(
                    f"conf {rec['confidence'] * 100:.1f}%",
                    fontsize=9,
                )
                ax_o.axis('off')

                # ── bottom row: GradCAM overlay ───────────────────────────
                ax_g = axes[1, col_i]
                ax_g.imshow(rec['overlay'])
                pred_name = short(class_names[rec['pred_idx']])
                color = 'green' if rec['correct'] else 'crimson'
                ax_g.set_title(f"pred: {pred_name}", fontsize=9, color=color)
                ax_g.axis('off')

            # Row labels
            axes[0, 0].set_ylabel('Original',  fontsize=10, rotation=90, va='center')
            axes[1, 0].set_ylabel('Grad-CAM',  fontsize=10, rotation=90, va='center')

            fig.suptitle(
                f'Class: {cls_name}\n'
                '(activation for true class  ·  JET colormap: red = high activation)',
                fontsize=12, fontweight='bold',
            )
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()

    print(f'[OK] Detailed PDF: {out_path}')


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Grad-CAM visualization – Stage 1 PlantVillage')
    parser.add_argument(
        '--checkpoint', default='checkpoints/stage1/stage1_plantvillage_best.pth')
    parser.add_argument(
        '--samples-per-class', type=int, default=4,
        help='Examples per class for GradCAM (default: 4)')
    parser.add_argument(
        '--out-dir', default='reports/gradcam_stage1')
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

    # ── Label encoder ──────────────────────────────────────────────────────────
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    class_names = [label_encoder.idx_to_class[i]
                   for i in range(label_encoder.num_classes)]

    # ── Dataset (test split only) ──────────────────────────────────────────────
    transform = create_transforms(image_size=224, is_training=False)
    full_ds   = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder,
        transform=transform,
    )
    _, _, test_ds = train_val_test_split(
        full_ds,
        train_ratio=0.70, val_ratio=0.15, test_ratio=0.15,
        seed=42,
    )
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    print(f'Test set: {len(test_ds)} images')

    # ── Model ──────────────────────────────────────────────────────────────────
    # IMPORTANT: do NOT call ipex.optimize() — gradient hooks are incompatible
    # with IPEX-fused layers.  Model runs in float32 for correct GradCAM grads.
    model = create_model(
        num_classes=label_encoder.num_classes,
        pretrained=False,
        device=device,
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Model loaded  (epoch {ckpt['epoch']})")

    # ── Collect test records ───────────────────────────────────────────────────
    records   = collect_test_records(loader, model, device)
    n_correct = sum(r['correct'] for r in records)
    print(f'Test accuracy: {n_correct}/{len(records)} = '
          f'{n_correct / len(records) * 100:.2f}%')

    # ── Select samples per class ───────────────────────────────────────────────
    by_class = defaultdict(list)
    for r in records:
        by_class[r['true_idx']].append(r)

    rng      = random.Random(args.seed)
    selected = {}
    for cls_idx, recs in sorted(by_class.items()):
        correct   = [r for r in recs if r['correct']]
        incorrect = [r for r in recs if not r['correct']]
        # Prefer correctly classified; fill with errors only if needed
        pool    = rng.sample(correct, min(args.samples_per_class, len(correct)))
        deficit = args.samples_per_class - len(pool)
        if deficit > 0 and incorrect:
            pool += rng.sample(incorrect, min(deficit, len(incorrect)))
        selected[cls_idx] = pool

    total_cams = sum(len(v) for v in selected.values())
    print(f'GradCAM targets: {total_cams} images '
          f'({len(selected)} classes × up to {args.samples_per_class} each)')

    # ── GradCAM ────────────────────────────────────────────────────────────────
    # GradCAM hooks on model.model.convnext.encoder.stages[-1]  (7×7 feature map)
    gradcam = GradCAM(model)
    compute_gradcams(selected, gradcam, device)

    # ── Save outputs ───────────────────────────────────────────────────────────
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
