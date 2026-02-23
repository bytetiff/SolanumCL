"""
Grad-CAM: Stage 3 Combined (PV+PD+TV) модель — объединённый тест PV+PD+TV.

Загружает все три тест-сета, объединяет их и строит единую визуализацию
по всем классам, присутствующим хотя бы в одном датасете.

Генерирует:
  1. gradcam_grid.pdf     — сводная сетка (строки=классы, ячейки=GradCAM overlay)
  2. gradcam_detailed.pdf — детальный PDF (страница на класс: original + overlay)

Запуск:
    python generate_gradcam_stage3c_on_all.py
    python generate_gradcam_stage3c_on_all.py --samples-per-class 4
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


def denormalize(tensor: torch.Tensor) -> np.ndarray:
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


@torch.no_grad()
def collect_records(loader: DataLoader, model: torch.nn.Module,
                    device: torch.device, source: str) -> list:
    records = []
    for images, labels in tqdm(loader, desc=f'Inference ({source})'):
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
                'source':       source,
            })
    return records


def compute_gradcams(selected: dict, gradcam: GradCAM,
                     device: torch.device) -> None:
    for cls_idx, recs in tqdm(selected.items(), desc='GradCAM by class'):
        for rec in recs:
            img_t = rec['image_tensor'].unsqueeze(0).to(device)
            with torch.enable_grad():
                cam = gradcam.generate_cam(img_t, target_class=rec['true_idx'])
            rec['cam']     = cam
            rec['overlay'] = make_overlay(rec['original_img'], cam)


def plot_summary_grid(selected: dict, class_names: list,
                      out_path: Path, spc: int) -> None:
    classes = sorted(selected.keys())
    n_cls, n_cols = len(classes), spc

    fig, axes = plt.subplots(
        n_cls, n_cols,
        figsize=(1.9 + n_cols * 2.3, n_cls * 2.3),
    )
    if n_cls  == 1: axes = axes.reshape(1, -1)
    if n_cols == 1: axes = axes.reshape(-1, 1)

    for row_i, cls_idx in enumerate(classes):
        for col_i in range(n_cols):
            ax = axes[row_i, col_i]
            if col_i < len(selected[cls_idx]):
                rec  = selected[cls_idx][col_i]
                ax.imshow(rec['overlay'])
                mark = '' if rec['correct'] else '  \u2717'
                ax.set_title(f"{rec['confidence']*100:.1f}%{mark}", fontsize=8.5, pad=2)
            ax.axis('off')
            if col_i == 0:
                ax.set_ylabel(short(class_names[cls_idx]), fontsize=9,
                              rotation=0, labelpad=65, va='center', ha='right')

    fig.suptitle(
        'Grad-CAM  —  Stage 3 Combined (PV+PD+TV) модель  ×  PV+PD+TV test set\n'
        'Все классы объединённого датасета  ·  ConvNeXt-Tiny last encoder stage',
        fontsize=10.5, fontweight='bold', y=1.005)
    plt.tight_layout(rect=[0.13, 0, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight', format='pdf')
    plt.close()
    print(f'[OK] Summary grid: {out_path}')


def plot_detailed_pdf(selected: dict, class_names: list,
                      out_path: Path, spc: int) -> None:
    with PdfPages(out_path) as pdf:
        pdf.infodict()['Title'] = 'Grad-CAM Stage3-Combined on PV+PD+TV'
        for cls_idx in sorted(selected.keys()):
            recs = selected[cls_idx][:spc]
            n    = len(recs)
            fig, axes = plt.subplots(2, n, figsize=(n * 2.9 + 0.5, 6.4))
            if n == 1: axes = axes.reshape(2, 1)
            for col_i, rec in enumerate(recs):
                axes[0, col_i].imshow(rec['original_img'])
                src_label = rec['source']
                axes[0, col_i].set_title(
                    f"conf {rec['confidence']*100:.1f}%\n[{src_label}]", fontsize=8)
                axes[0, col_i].axis('off')
                axes[1, col_i].imshow(rec['overlay'])
                pred_name = short(class_names[rec['pred_idx']]) \
                    if rec['pred_idx'] < len(class_names) else f'idx={rec["pred_idx"]}'
                axes[1, col_i].set_title(f"pred: {pred_name}", fontsize=9,
                                         color='green' if rec['correct'] else 'crimson')
                axes[1, col_i].axis('off')
            axes[0, 0].set_ylabel('Original',  fontsize=10, rotation=90, va='center')
            axes[1, 0].set_ylabel('Grad-CAM',  fontsize=10, rotation=90, va='center')
            n_correct = sum(r['correct'] for r in recs)
            fig.suptitle(f'Class: {short(class_names[cls_idx])}  [{n_correct}/{n} correct]\n'
                         'Stage 3 Combined  ×  PV+PD+TV test set',
                         fontsize=12, fontweight='bold')
            plt.tight_layout()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close()
    print(f'[OK] Detailed PDF: {out_path}')


def main():
    parser = argparse.ArgumentParser(
        description='Grad-CAM: Stage3 Combined model on PV+PD+TV combined test set')
    parser.add_argument('--checkpoint',
        default='checkpoints/stage3_combined/stage3_combined_best.pth')
    parser.add_argument('--samples-per-class', type=int, default=4,
        help='Примеров на класс (default: 4)')
    parser.add_argument('--out-dir', default='reports/gradcam_stage3c_on_all')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('xpu') if torch.xpu.is_available() else torch.device('cpu')
    print(f'Device: {device}\nCheckpoint: {args.checkpoint}')

    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    class_names = [label_encoder.idx_to_class[i] for i in range(label_encoder.num_classes)]

    transform = create_transforms(image_size=224, is_training=False)

    # ── PlantVillage test (seed=42, 70/15/15) ─────────────────────────────────
    pv_full = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder, transform=transform)
    _, _, pv_test = train_val_test_split(pv_full, 0.70, 0.15, 0.15, seed=42)
    pv_loader = DataLoader(pv_test, batch_size=32, shuffle=False, num_workers=0)
    print(f'PlantVillage test:  {len(pv_test)} изображений')

    # ── PlantDoc test (официальный сплит) ─────────────────────────────────────
    pd_test = TomatoDataset(
        root_dir=Path('src/data/raw/plantdoc/test'),
        label_encoder=label_encoder, transform=transform)
    pd_loader = DataLoader(pd_test, batch_size=32, shuffle=False, num_workers=0)
    print(f'PlantDoc test:      {len(pd_test)} изображений')

    # ── TomatoVillage test (официальный сплит) ────────────────────────────────
    tv_test = TomatoDataset(
        root_dir=Path('src/data/raw/Tomato-Village/test'),
        label_encoder=label_encoder, transform=transform)
    tv_loader = DataLoader(tv_test, batch_size=32, shuffle=False, num_workers=0)
    print(f'TomatoVillage test: {len(tv_test)} изображений')

    # ── Модель (NO ipex.optimize — несовместимо с GradCAM) ────────────────────
    model = create_model(num_classes=label_encoder.num_classes, pretrained=False, device=device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Model loaded (epoch {ckpt['epoch']})")

    # ── Inference на всех трёх тест-сетах ────────────────────────────────────
    records  = collect_records(pv_loader, model, device, 'PV')
    records += collect_records(pd_loader, model, device, 'PD')
    records += collect_records(tv_loader, model, device, 'TV')

    n_correct = sum(r['correct'] for r in records)
    print(f'\nОбщая accuracy (Stage3c, PV+PD+TV test): '
          f'{n_correct}/{len(records)} = {n_correct/len(records)*100:.2f}%')

    # ── Выборка: preferred correct, fallback incorrect ────────────────────────
    by_class = defaultdict(list)
    for r in records:
        by_class[r['true_idx']].append(r)

    rng = random.Random(args.seed); selected = {}
    for cls_idx, recs in sorted(by_class.items()):
        correct   = [r for r in recs if r['correct']]
        incorrect = [r for r in recs if not r['correct']]
        pool    = rng.sample(correct, min(args.samples_per_class, len(correct)))
        deficit = args.samples_per_class - len(pool)
        if deficit > 0 and incorrect:
            pool += rng.sample(incorrect, min(deficit, len(incorrect)))
        if pool: selected[cls_idx] = pool

    print(f'GradCAM targets: {sum(len(v) for v in selected.values())} images '
          f'({len(selected)} classes × up to {args.samples_per_class})')

    # ── GradCAM ────────────────────────────────────────────────────────────────
    gradcam = GradCAM(model)
    compute_gradcams(selected, gradcam, device)

    # ── Вывод ─────────────────────────────────────────────────────────────────
    plot_summary_grid(selected, class_names, out_dir / 'gradcam_grid.pdf', args.samples_per_class)
    plot_detailed_pdf(selected, class_names, out_dir / 'gradcam_detailed.pdf', args.samples_per_class)
    print(f'\nAll GradCAM outputs saved to: {out_dir}')


if __name__ == '__main__':
    main()
