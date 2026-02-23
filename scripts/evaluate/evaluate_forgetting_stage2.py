"""
Оценка catastrophic forgetting после Stage 2.

Запускает каждый Stage 2 чекпоинт на:
  - PlantVillage test (измеряет забывание)
  - PlantDoc test    (измеряет адаптацию к новому домену)

Итоговая таблица сравнения выводится в консоль и сохраняется в
  reports/forgetting/stage2_forgetting_report.txt

Запуск:
    python evaluate_forgetting_stage2.py
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.data import (
    UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
)
from src.models import create_model


# ─── Inference ────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, device):
    """Возвращает (all_labels, all_preds, all_probs)."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in tqdm(loader, desc='  Inference', leave=False):
        images = images.to(device)
        logits = model(images)
        probs  = F.softmax(logits.float(), dim=1)
        preds  = probs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return (np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs))


def compute_metrics(labels, preds):
    return {
        'accuracy':          accuracy_score(labels, preds),
        'precision_macro':   precision_score(labels, preds, average='macro',    zero_division=0),
        'recall_macro':      recall_score   (labels, preds, average='macro',    zero_division=0),
        'f1_macro':          f1_score       (labels, preds, average='macro',    zero_division=0),
        'f1_weighted':       f1_score       (labels, preds, average='weighted', zero_division=0),
    }


# ─── Load model ───────────────────────────────────────────────────────────────

def load_model(checkpoint_path, num_classes, device):
    model = create_model(num_classes=num_classes, pretrained=False, device=device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    epoch = ckpt.get('epoch', '?')
    print(f'  Loaded: {checkpoint_path}  (epoch {epoch})')
    return model


# ─── Report helpers ───────────────────────────────────────────────────────────

def fmt(metrics):
    return (f"Acc {metrics['accuracy']*100:5.2f}%  "
            f"P {metrics['precision_macro']*100:5.2f}%  "
            f"R {metrics['recall_macro']*100:5.2f}%  "
            f"F1 {metrics['f1_macro']*100:5.2f}%")


def build_report(labels, preds, class_names):
    present = sorted(set(labels.tolist()) | set(preds.tolist()))
    names   = [class_names[i] for i in present if i < len(class_names)]
    return classification_report(
        labels, preds,
        labels=present, target_names=names,
        digits=4, zero_division=0
    )


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    device = (torch.device('xpu') if torch.xpu.is_available()
              else torch.device('cpu'))
    print(f'Device: {device}\n')

    # Label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    class_names = [label_encoder.idx_to_class[i]
                   for i in range(label_encoder.num_classes)]

    val_transform = create_transforms(image_size=224, is_training=False)

    # ── Dataset 1: PlantVillage test split (seed=42, 70/15/15) ────────────────
    print('Загрузка PlantVillage test split...')
    pv_full = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder,
        transform=val_transform,
    )
    _, _, pv_test = train_val_test_split(
        pv_full, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )
    pv_loader = DataLoader(pv_test, batch_size=32, shuffle=False, num_workers=0)
    print(f'  PlantVillage test: {len(pv_test)} изображений\n')

    # ── Dataset 2: PlantDoc test (официальный сплит авторов) ──────────────────
    print('Загрузка PlantDoc test...')
    pd_test = TomatoDataset(
        root_dir=Path('src/data/raw/plantdoc/test'),
        label_encoder=label_encoder,
        transform=val_transform,
    )
    pd_loader = DataLoader(pd_test, batch_size=32, shuffle=False, num_workers=0)
    print(f'  PlantDoc test: {len(pd_test)} изображений\n')

    # ── Чекпоинты для сравнения ────────────────────────────────────────────────
    checkpoints = {
        'Stage 1  (PV only)':       'checkpoints/stage1/stage1_plantvillage_best.pth',
        'Stage 2  (PD only)':       'checkpoints/stage2/stage2_plantdoc_best.pth',
        'Stage 2C (PV + PD)':       'checkpoints/stage2_combined/stage2_combined_best.pth',
    }

    results = {}   # {name: {'pv': metrics, 'pd': metrics}}
    reports = {}   # {name: {'pv': str, 'pd': str}}

    for name, ckpt_path in checkpoints.items():
        path = Path(ckpt_path)
        if not path.exists():
            print(f'[SKIP] {name}: чекпоинт не найден ({ckpt_path})')
            continue

        print(f'\n{"="*60}')
        print(f'Модель: {name}')
        print(f'{"="*60}')

        model = load_model(path, label_encoder.num_classes, device)

        # PlantVillage
        print('  → PlantVillage test:')
        pv_labels, pv_preds, _ = run_inference(model, pv_loader, device)
        pv_metrics = compute_metrics(pv_labels, pv_preds)
        print(f'     {fmt(pv_metrics)}')

        # PlantDoc
        print('  → PlantDoc test:')
        pd_labels, pd_preds, _ = run_inference(model, pd_loader, device)
        pd_metrics = compute_metrics(pd_labels, pd_preds)
        print(f'     {fmt(pd_metrics)}')

        results[name] = {'pv': pv_metrics, 'pd': pd_metrics}
        reports[name] = {
            'pv': build_report(pv_labels, pv_preds, class_names),
            'pd': build_report(pd_labels, pd_preds, class_names),
        }

        del model

    # ── Сводная таблица ────────────────────────────────────────────────────────
    sep = '─' * 80
    lines = [
        '',
        sep,
        'СВОДНАЯ ТАБЛИЦА: Catastrophic Forgetting — Stage 2',
        sep,
        f"{'Модель':<22}  {'Dataset':<12}  {'Accuracy':>9}  {'P macro':>8}  "
        f"{'R macro':>8}  {'F1 macro':>9}  {'F1 w-avg':>9}",
        sep,
    ]

    for name, res in results.items():
        for ds_key, ds_label in [('pv', 'PlantVillage'), ('pd', 'PlantDoc')]:
            m = res[ds_key]
            lines.append(
                f"{name:<22}  {ds_label:<12}  "
                f"{m['accuracy']*100:8.2f}%  "
                f"{m['precision_macro']*100:7.2f}%  "
                f"{m['recall_macro']*100:7.2f}%  "
                f"{m['f1_macro']*100:8.2f}%  "
                f"{m['f1_weighted']*100:8.2f}%"
            )
        lines.append('')

    # Расчёт forgetting
    if ('Stage 1  (PV only)' in results and
            'Stage 2  (PD only)' in results):
        s1_pv  = results['Stage 1  (PV only)']['pv']['accuracy']
        s2_pv  = results['Stage 2  (PD only)']['pv']['accuracy']
        forget = (s1_pv - s2_pv) * 100
        lines += [
            sep,
            f'Forgetting (PV): Stage1 {s1_pv*100:.2f}% → Stage2-PD {s2_pv*100:.2f}%'
            f'  |  Δ = {forget:+.2f}%',
        ]

    if ('Stage 1  (PV only)' in results and
            'Stage 2C (PV + PD)' in results):
        s1_pv  = results['Stage 1  (PV only)']['pv']['accuracy']
        s2c_pv = results['Stage 2C (PV + PD)']['pv']['accuracy']
        retain = (s2c_pv - s1_pv) * 100
        lines.append(
            f'Retention (PV): Stage1 {s1_pv*100:.2f}% → Stage2-Comb {s2c_pv*100:.2f}%'
            f'  |  Δ = {retain:+.2f}%'
        )
    lines.append(sep)

    summary = '\n'.join(lines)
    print(summary)

    # ── Сохранение отчёта ──────────────────────────────────────────────────────
    out_dir = Path('reports/forgetting')
    out_dir.mkdir(parents=True, exist_ok=True)

    report_path = out_dir / 'stage2_forgetting_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(summary + '\n\n')
        for name, reps in reports.items():
            f.write(f'\n{"="*60}\n')
            f.write(f'{name} — PlantVillage\n')
            f.write(f'{"="*60}\n')
            f.write(reps['pv'])
            f.write(f'\n{"="*60}\n')
            f.write(f'{name} — PlantDoc\n')
            f.write(f'{"="*60}\n')
            f.write(reps['pd'])
            f.write('\n')

    print(f'\n[OK] Отчёт сохранён: {report_path}')


if __name__ == '__main__':
    main()
