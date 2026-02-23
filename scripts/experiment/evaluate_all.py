"""
Все оценки для одного прогона эксперимента.

Запускает inference для всех чекпоинтов на всех датасетах,
сохраняет confusion matrix PNG + classification report TXT,
и записывает все accuracy в metrics.json.

Запуск:
    python evaluate_all.py --run-id 01
    python evaluate_all.py --run-id 01 --pv-split-seed 42
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
from src.models import create_model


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


# ─── Модель ───────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, num_classes: int,
               device: torch.device) -> tuple[torch.nn.Module, int]:
    model = create_model(num_classes=num_classes, pretrained=False, device=device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt['epoch']


# ─── Inference ────────────────────────────────────────────────────────────────

def run_inference(model: torch.nn.Module, loader: DataLoader,
                  device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Inference', leave=False):
            images = images.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(images)
            all_labels.extend(labels.numpy())
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
    return np.array(all_labels), np.array(all_preds)


# ─── Сохранение отчёта ────────────────────────────────────────────────────────

def save_evaluation(all_labels: np.ndarray, all_preds: np.ndarray,
                    class_indices: list[int],
                    class_names_full: list[str],
                    class_names_short: list[str],
                    title: str,
                    save_dir: Path,
                    cm_filename: str,
                    report_filename: str) -> float:
    """
    Сохраняет confusion matrix PNG и classification report TXT.
    Возвращает accuracy (micro avg recall).
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm      = confusion_matrix(all_labels, all_preds, labels=class_indices)
    row_sum = cm.sum(axis=1).astype(float)
    row_sum[row_sum == 0] = 1
    cm_norm = cm.astype(float) / row_sum[:, np.newaxis]

    n = len(class_indices)
    fig, ax = plt.subplots(figsize=(max(10, n * 0.9), max(8, n * 0.8)))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names_short, yticklabels=class_names_short,
                cbar_kws={'label': 'Recall (row-normalized)'}, ax=ax, vmin=0, vmax=1)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=14)
    ax.set_ylabel('True Label', fontsize=11)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    plt.tight_layout()
    plt.savefig(save_dir / cm_filename, dpi=150, bbox_inches='tight')
    plt.close()

    # ── Classification report ─────────────────────────────────────────────────
    report = classification_report(
        all_labels, all_preds,
        labels=class_indices, target_names=class_names_full,
        digits=5, zero_division=0,
    )
    report = report.replace('     micro avg', '      accuracy')
    (save_dir / report_filename).write_text(report, encoding='utf-8')

    # ── Accuracy ──────────────────────────────────────────────────────────────
    # micro avg recall = # correct на данных классах / всего примеров
    mask    = np.isin(all_labels, class_indices)
    correct = (all_labels[mask] == all_preds[mask]).sum()
    total   = mask.sum()
    acc     = correct / total if total > 0 else 0.0
    return float(acc)


# ─── Наборы данных ────────────────────────────────────────────────────────────

def get_pv_test(label_encoder, transform, pv_split_seed: int):
    full_ds = TomatoDataset(
        root_dir=Path('src/data/raw/plantvillage'),
        label_encoder=label_encoder, transform=transform)
    _, _, test_ds = train_val_test_split(
        full_ds, 0.70, 0.15, 0.15, seed=pv_split_seed)
    indices = sorted(label_encoder.transform(c) for c in full_ds.classes)
    return test_ds, indices


def get_pd_test(label_encoder, transform):
    test_ds = TomatoDataset(
        root_dir=Path('src/data/raw/plantdoc/test'),
        label_encoder=label_encoder, transform=transform)
    indices = sorted(label_encoder.transform(c) for c in test_ds.classes)
    return test_ds, indices


def get_tv_test(label_encoder, transform):
    test_ds = TomatoDataset(
        root_dir=Path('src/data/raw/Tomato-Village/test'),
        label_encoder=label_encoder, transform=transform)
    indices = sorted(label_encoder.transform(c) for c in test_ds.classes)
    return test_ds, indices


def make_names(indices, label_encoder):
    full  = [label_encoder.idx_to_class[i] for i in indices]
    short = [SHORT.get(n, n) for n in full]
    return full, short


# ─── Главная функция ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Все оценки для одного прогона')
    parser.add_argument('--run-id',        required=True)
    parser.add_argument('--pv-split-seed', type=int, default=42,
                        help='Seed для сплита PlantVillage (default: 42, фиксирован)')
    args = parser.parse_args()

    run_id = args.run_id
    ckpt_base   = Path(f'checkpoints/runs/run_{run_id}')
    report_base = Path(f'reports/runs/run_{run_id}')

    device = torch.device('xpu') if torch.xpu.is_available() else torch.device('cpu')
    print(f'Device: {device}  |  run_id: {run_id}')

    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path('checkpoints/stage1/label_encoder.json'))
    n_cls = label_encoder.num_classes

    transform = create_transforms(image_size=224, is_training=False)

    # Датасеты (загружаем один раз)
    pv_test, pv_idx = get_pv_test(label_encoder, transform, args.pv_split_seed)
    pd_test, pd_idx = get_pd_test(label_encoder, transform)
    tv_test, tv_idx = get_tv_test(label_encoder, transform)

    pv_full, pv_short = make_names(pv_idx, label_encoder)
    pd_full, pd_short = make_names(pd_idx, label_encoder)
    tv_full, tv_short = make_names(tv_idx, label_encoder)

    pv_loader = DataLoader(pv_test, batch_size=32, shuffle=False, num_workers=0)
    pd_loader = DataLoader(pd_test, batch_size=32, shuffle=False, num_workers=0)
    tv_loader = DataLoader(tv_test, batch_size=32, shuffle=False, num_workers=0)

    print(f'PV test: {len(pv_test)}  |  PD test: {len(pd_test)}  |  TV test: {len(tv_test)}')

    metrics = {}

    # ── Вспомогательные функции ────────────────────────────────────────────────
    def eval_on(stage_label: str, ckpt_path: Path,
                loader, class_idx, names_full, names_short,
                dataset_label: str, cm_name: str, report_name: str,
                cm_title: str) -> float:
        print(f'\n[{stage_label} → {dataset_label}] checkpoint={ckpt_path.name}')
        model, epoch = load_model(str(ckpt_path), n_cls, device)
        print(f'  Epoch: {epoch}')
        labels, preds = run_inference(model, loader, device)
        del model
        return save_evaluation(
            labels, preds, class_idx, names_full, names_short,
            cm_title,
            report_base / 'confusion_matrices' / stage_label,
            cm_name, report_name,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 1: обучена на PV → оцениваем на PV
    # ─────────────────────────────────────────────────────────────────────────
    ckpt_s1 = ckpt_base / 'stage1' / 'stage1_plantvillage_best.pth'
    metrics['stage1_pv'] = eval_on(
        'stage1', ckpt_s1, pv_loader, pv_idx, pv_full, pv_short, 'PV',
        'cm_stage1_pv.png', 'report_stage1_pv.txt',
        'Stage 1 (PV only)  ×  PlantVillage test')
    print(f'  Accuracy: {metrics["stage1_pv"]*100:.5f}%')

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 2 PD-only: PV→PD → оцениваем на PV (forgetting) и PD
    # ─────────────────────────────────────────────────────────────────────────
    ckpt_s2 = ckpt_base / 'stage2' / 'stage2_plantdoc_best.pth'

    metrics['stage2pd_pv'] = eval_on(
        'stage2_on_pv', ckpt_s2, pv_loader, pv_idx, pv_full, pv_short, 'PV',
        'cm_stage2pd_pv.png', 'report_stage2pd_pv.txt',
        'Stage 2 PD-only  ×  PlantVillage test  (forgetting)')
    print(f'  Accuracy PV: {metrics["stage2pd_pv"]*100:.5f}%')

    metrics['stage2pd_pd'] = eval_on(
        'stage2_on_pd', ckpt_s2, pd_loader, pd_idx, pd_full, pd_short, 'PD',
        'cm_stage2pd_pd.png', 'report_stage2pd_pd.txt',
        'Stage 2 PD-only  ×  PlantDoc test')
    print(f'  Accuracy PD: {metrics["stage2pd_pd"]*100:.5f}%')

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 2 Combined: PV+PD joint → оцениваем на PV и PD
    # ─────────────────────────────────────────────────────────────────────────
    ckpt_s2c = ckpt_base / 'stage2_combined' / 'stage2_combined_best.pth'

    metrics['stage2c_pv'] = eval_on(
        'stage2c_on_pv', ckpt_s2c, pv_loader, pv_idx, pv_full, pv_short, 'PV',
        'cm_stage2c_pv.png', 'report_stage2c_pv.txt',
        'Stage 2 Combined (PV+PD)  ×  PlantVillage test')
    print(f'  Accuracy PV: {metrics["stage2c_pv"]*100:.5f}%')

    metrics['stage2c_pd'] = eval_on(
        'stage2c_on_pd', ckpt_s2c, pd_loader, pd_idx, pd_full, pd_short, 'PD',
        'cm_stage2c_pd.png', 'report_stage2c_pd.txt',
        'Stage 2 Combined (PV+PD)  ×  PlantDoc test')
    print(f'  Accuracy PD: {metrics["stage2c_pd"]*100:.5f}%')

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 3 TV-only: PV→PD→TV → оцениваем на PV, PD, TV
    # ─────────────────────────────────────────────────────────────────────────
    ckpt_s3 = ckpt_base / 'stage3' / 'stage3_tomatovillage_best.pth'

    metrics['stage3_pv'] = eval_on(
        'stage3_on_pv', ckpt_s3, pv_loader, pv_idx, pv_full, pv_short, 'PV',
        'cm_stage3_pv.png', 'report_stage3_pv.txt',
        'Stage 3 (PV→PD→TV)  ×  PlantVillage test  (forgetting)')
    print(f'  Accuracy PV: {metrics["stage3_pv"]*100:.5f}%')

    metrics['stage3_pd'] = eval_on(
        'stage3_on_pd', ckpt_s3, pd_loader, pd_idx, pd_full, pd_short, 'PD',
        'cm_stage3_pd.png', 'report_stage3_pd.txt',
        'Stage 3 (PV→PD→TV)  ×  PlantDoc test  (forgetting)')
    print(f'  Accuracy PD: {metrics["stage3_pd"]*100:.5f}%')

    metrics['stage3_tv'] = eval_on(
        'stage3_on_tv', ckpt_s3, tv_loader, tv_idx, tv_full, tv_short, 'TV',
        'cm_stage3_tv.png', 'report_stage3_tv.txt',
        'Stage 3 (PV→PD→TV)  ×  TomatoVillage test')
    print(f'  Accuracy TV: {metrics["stage3_tv"]*100:.5f}%')

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 3 Combined: PV→PD→PV+PD+TV → оцениваем на PV, PD, TV
    # ─────────────────────────────────────────────────────────────────────────
    ckpt_s3c = ckpt_base / 'stage3_combined' / 'stage3_combined_best.pth'

    metrics['stage3c_pv'] = eval_on(
        'stage3c_on_pv', ckpt_s3c, pv_loader, pv_idx, pv_full, pv_short, 'PV',
        'cm_stage3c_pv.png', 'report_stage3c_pv.txt',
        'Stage 3 Combined (PV+PD+TV)  ×  PlantVillage test')
    print(f'  Accuracy PV: {metrics["stage3c_pv"]*100:.5f}%')

    metrics['stage3c_pd'] = eval_on(
        'stage3c_on_pd', ckpt_s3c, pd_loader, pd_idx, pd_full, pd_short, 'PD',
        'cm_stage3c_pd.png', 'report_stage3c_pd.txt',
        'Stage 3 Combined (PV+PD+TV)  ×  PlantDoc test')
    print(f'  Accuracy PD: {metrics["stage3c_pd"]*100:.5f}%')

    metrics['stage3c_tv'] = eval_on(
        'stage3c_on_tv', ckpt_s3c, tv_loader, tv_idx, tv_full, tv_short, 'TV',
        'cm_stage3c_tv.png', 'report_stage3c_tv.txt',
        'Stage 3 Combined (PV+PD+TV)  ×  TomatoVillage test')
    print(f'  Accuracy TV: {metrics["stage3c_tv"]*100:.5f}%')

    # ─────────────────────────────────────────────────────────────────────────
    # Сохраняем metrics.json для агрегации
    # ─────────────────────────────────────────────────────────────────────────
    out = {
        'run_id':   run_id,
        'accuracy': metrics,
    }
    metrics_path = report_base / 'metrics.json'
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'\n[OK] Метрики сохранены: {metrics_path}')

    # Итоговая таблица
    print(f'\n{"─"*54}')
    print(f'{"Этап":<28} {"PV":>8} {"PD":>8} {"TV":>8}')
    print(f'{"─"*54}')
    def f(k): return f'{metrics[k]*100:.2f}%' if k in metrics else '  —   '
    rows = [
        ('Stage 1  (PV only)',        'stage1_pv',  None,         None),
        ('Stage 2  (PV→PD)',          'stage2pd_pv','stage2pd_pd', None),
        ('Stage 2c (PV+PD)',          'stage2c_pv', 'stage2c_pd',  None),
        ('Stage 3  (PV→PD→TV) seq.', 'stage3_pv',  'stage3_pd',  'stage3_tv'),
        ('Stage 3c (PV+PD+TV)',       'stage3c_pv', 'stage3c_pd', 'stage3c_tv'),
    ]
    for name, k_pv, k_pd, k_tv in rows:
        pv = f(k_pv) if k_pv else '  —   '
        pd_ = f(k_pd) if k_pd else '  —   '
        tv = f(k_tv) if k_tv else '  —   '
        print(f'{name:<28} {pv:>8} {pd_:>8} {tv:>8}')
    print(f'{"─"*54}')


if __name__ == '__main__':
    main()
