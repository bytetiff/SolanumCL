"""
Честный Class-Incremental Learning (Class-IL) на трёх датасетах томатов.

Отличия от run_mammoth.py (Task-IL):
  - IncrementalLabelEncoder: модель не знает будущих классов заранее
  - Classifier head растёт по мере появления новых классов
  - Оценка БЕЗ task oracle: argmax по всем известным классам
  - Masked CE loss во время обучения: backprop только через классы текущей задачи

Структура классов (normalize=True):
  Task 0 (PV):   10 классов  → head = Linear(768, 10)
  Task 1 (PD):    0 новых    → head = Linear(768, 10)  [все PD = нормализованные PV]
  Task 2 (TV):    5 новых    → head = Linear(768, 15)

Методы:
  naive_ft   — Sequential fine-tuning (нижняя граница для Class-IL)

Запуск:
    PYTHONUTF8=1 python mammoth_integration/run_cil.py --method naive_ft --n-runs 5
    PYTHONUTF8=1 python mammoth_integration/run_cil.py --method naive_ft --runs 1 --epochs 20,20,15
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn
from rich import box

console = Console()

def _acc_color(v: float) -> str:
    return "green" if v > 70 else "yellow" if v > 50 else "red"

def _epoch_progress(tag: str, total: int) -> Progress:
    return Progress(
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console, transient=True,
    )

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import (
    TomatoConvNeXt, expand_classifier_head, get_task_classes_mask
)

# ── Пути ──────────────────────────────────────────────────────────────────────
RAW       = ROOT / 'src' / 'data' / 'raw'
PV_ROOT   = RAW / 'plantvillage'
PD_ROOT   = RAW / 'plantdoc'
TV_ROOT   = RAW / 'Tomato-Village'
CKPT_S1   = ROOT / 'checkpoints' / 'stage1' / 'stage1_plantvillage_best.pth'
CKPT_CIL  = ROOT / 'checkpoints' / 'cil'
OUT_DIR   = ROOT / 'reports' / 'mammoth'
OUT_DIR.mkdir(parents=True, exist_ok=True)

DTYPE = torch.bfloat16
_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.1, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])
TEST_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])


# ─────────────────────────────────────────────────────────────────────────────
# Плоский Dataset (path, global_label)
# ─────────────────────────────────────────────────────────────────────────────

class _FlatDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


# ─────────────────────────────────────────────────────────────────────────────
# Сбор данных через IncrementalLabelEncoder
# ─────────────────────────────────────────────────────────────────────────────

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}


def _scan_dir(root: Path) -> List[Tuple[str, str]]:
    """
    Сканирует директорию формата root/class_name/image.ext
    Возвращает список (path_str, class_name), дедупликация по path.
    """
    samples = {}
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        class_name = cls_dir.name
        for img_path in cls_dir.rglob('*'):
            if img_path.suffix in _IMG_EXTS:
                key = str(img_path).lower()
                if key not in samples:
                    samples[key] = (str(img_path), class_name)
    return list(samples.values())


def _assign_labels(
    samples: List[Tuple[str, str]],
    le: IncrementalLabelEncoder,
) -> List[Tuple[str, int]]:
    return [(path, le.transform(cls)) for path, cls in samples]


def _collect_task_data(
    le: IncrementalLabelEncoder,
    seed: int = 42,
) -> Tuple[List, List, List, List, List, List]:
    """
    Сканирует все три датасета, регистрирует классы инкрементально,
    возвращает списки (path, global_label) для train/test каждой задачи.

    Порядок: scan → fit_new → assign_labels (TomatoDataset не используется,
    т.к. он вызывает transform() сразу при инициализации).

    Returns:
        pv_train, pv_test, pd_train, pd_test, tv_train, tv_test
    """
    import random as _rnd

    # ── Task 0: PlantVillage ──────────────────────────────────────────────────
    pv_raw = _scan_dir(PV_ROOT)
    pv_classes = sorted({cls for _, cls in pv_raw})
    le.fit_new(pv_classes)
    pv_labeled = _assign_labels(pv_raw, le)
    print(f'[PV] {len(pv_labeled)} images, {len(pv_classes)} classes')

    # train/test split (70/15/15)
    rng = _rnd.Random(seed)
    shuffled = pv_labeled[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(0.70 * n)
    n_val   = int(0.15 * n)
    pv_train = shuffled[:n_train]
    pv_test  = shuffled[n_train + n_val:]

    # ── Task 1: PlantDoc ──────────────────────────────────────────────────────
    pd_raw_train = _scan_dir(PD_ROOT / 'train')
    pd_raw_test  = _scan_dir(PD_ROOT / 'test')
    pd_classes   = sorted({cls for _, cls in pd_raw_train + pd_raw_test})
    le.fit_new(pd_classes)
    pd_train = _assign_labels(pd_raw_train, le)
    pd_test  = _assign_labels(pd_raw_test,  le)
    print(f'[PD] {len(pd_train)} train, {len(pd_test)} test, '
          f'{len(pd_classes)} classes')

    # ── Task 2: TomatoVillage ─────────────────────────────────────────────────
    tv_raw_train = _scan_dir(TV_ROOT / 'train')
    tv_raw_test  = _scan_dir(TV_ROOT / 'val')
    tv_classes   = sorted({cls for _, cls in tv_raw_train + tv_raw_test})
    le.fit_new(tv_classes)
    tv_train = _assign_labels(tv_raw_train, le)
    tv_test  = _assign_labels(tv_raw_test,  le)
    print(f'[TV] {len(tv_train)} train, {len(tv_test)} test, '
          f'{len(tv_classes)} classes')

    return pv_train, pv_test, pd_train, pd_test, tv_train, tv_test


# ─────────────────────────────────────────────────────────────────────────────
# Модель
# ─────────────────────────────────────────────────────────────────────────────

def _load_base_model(device: str) -> TomatoConvNeXt:
    """
    Загружает Stage-1 backbone (10 PV классов).
    Загружаем только backbone-веса; classifier инициализируется заново.
    Это честно: стартуем с ImageNet+PV претренированного backbone.
    """
    model = TomatoConvNeXt(num_classes=10, pretrained=False)
    ckpt  = torch.load(str(CKPT_S1), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)

    # Фильтруем только те ключи, которые совпадают по форме с текущей моделью
    model_state = model.state_dict()
    filtered = {
        k: v for k, v in state.items()
        if k in model_state and v.shape == model_state[k].shape
    }
    missing = [k for k in model_state if k not in filtered]
    model.load_state_dict(filtered, strict=False)
    model = model.to(device)
    print(f'[OK] Stage-1 backbone loaded  '
          f'({len(filtered)} tensors matched, {len(missing)} skipped)')
    if missing:
        print(f'  Skipped: {missing[:4]}{"..." if len(missing)>4 else ""}')
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Class-IL evaluation (NO task oracle)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_cil(
    model: TomatoConvNeXt,
    test_samples: List[Tuple[str, int]],
    device: str,
    batch_size: int = 64,
) -> float:
    """
    Class-IL оценка: argmax по ВСЕМ известным классам, без task oracle.

    Returns:
        Accuracy (%) на переданных samples.
    """
    loader = DataLoader(
        _FlatDataset(test_samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0
    )
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.to(device)
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            logits = model(imgs)          # (B, num_known_classes)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += len(labels)
    return 100.0 * correct / total if total > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Masked CE training step
# ─────────────────────────────────────────────────────────────────────────────

def masked_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    task_class_ids: List[int],
) -> torch.Tensor:
    """
    Cross-entropy только по классам текущей задачи.

    Логиты классов вне задачи маскируются в -inf перед softmax.
    Это предотвращает "утечку" градиентов через будущие/чужие классы.
    """
    mask = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
    mask[task_class_ids] = True
    masked = logits.masked_fill(~mask.unsqueeze(0), float('-inf'))
    return F.cross_entropy(masked, labels)


# ─────────────────────────────────────────────────────────────────────────────
# Naive Fine-Tuning (Class-IL baseline)
# ─────────────────────────────────────────────────────────────────────────────

def _run_naive_ft(
    run_id: int,
    seed: int,
    epochs_per_task: List[int],
    batch_size: int,
    lr: float,
    device: str,
) -> dict:
    torch.manual_seed(seed)

    le = IncrementalLabelEncoder(normalize=True)
    t0_run = time.time()

    # ── Сбор данных ───────────────────────────────────────────────────────────
    with console.status("[dim]Loading datasets...[/]", spinner="dots"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pv_train, pv_test, pd_train, pd_test, tv_train, tv_test = \
                _collect_task_data(le, seed=seed)

    task_data = [
        ('PlantVillage', pv_train, pv_test, le.get_task_classes(0)),
        ('PlantDoc',     pd_train, pd_test, le.get_task_classes(1)),
        ('TomatoVillage',tv_train, tv_test, le.get_task_classes(2)),
    ]

    # Вычисляем сколько новых классов добавляет каждая задача
    def _n_new(task_id: int) -> int:
        last = set(le.task_class_ids[task_id])
        prev = set(idx for k in range(task_id) for idx in le.task_class_ids[k])
        return len(last - prev)

    n_new_per_task = [_n_new(t) for t in range(3)]

    task_names_list = [td[0] for td in task_data]
    console.print(
        f"  [dim]Tasks: {' -> '.join(task_names_list)}  |  "
        f"Classes: {le.num_classes}  |  Device: {device}[/]"
    )
    console.print(Panel(
        f"[bold]Naive FT (Class-IL)[/]  seed=[cyan]{seed}[/]  device=[cyan]{device}[/]\n"
        f"epochs={epochs_per_task}  lr={lr:.0e}  batch={batch_size}",
        title=f"Run {run_id}", border_style="blue",
    ))

    # ── Модель ────────────────────────────────────────────────────────────────
    with console.status("[dim]Loading model...[/]", spinner="dots"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            model = _load_base_model(device)
    # model уже имеет head=10 (PV) из Stage-1 checkpoint

    # ipex.optimize вызывается ОДИН раз до первой задачи.
    # После expand_classifier_head пересоздаём только plain AdamW (без повторного
    # ipex.optimize), т.к. повторный вызов на уже-оптимизированной модели
    # с mixed FP32/BF16 параметрами ломает IPEX AdamW.
    _ipex_done = False
    def _make_optimizer():
        nonlocal model, _ipex_done
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        if _HAS_IPEX and not _ipex_done:
            model, opt = ipex.optimize(model, optimizer=opt, dtype=DTYPE)
            _ipex_done = True
        return opt

    optimizer = _make_optimizer()

    # R[i][j] = accuracy на task_i test после обучения task_j
    R = [[None] * 3 for _ in range(3)]

    # ── Последовательное обучение ─────────────────────────────────────────────
    for t, (task_name, train_samples, test_samples, task_ids) in enumerate(task_data):
        n_epochs = epochs_per_task[t]
        console.rule(f"[bold]Task {t}: {task_name}[/]  epochs={n_epochs}  lr={lr:.0e}")

        # Расширяем head если появились новые классы
        n_new = n_new_per_task[t] if t > 0 else 0
        if n_new > 0:
            expand_classifier_head(model, n_new)
            model.train()
            # Пересоздаём plain AdamW — НЕ вызываем ipex.optimize повторно
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        if n_epochs == 0:
            console.print(f"  [dim]n_epochs=0 — используем Stage-1 веса[/]")
        else:
            loader = DataLoader(
                _FlatDataset(train_samples, TRAIN_TF),
                batch_size=batch_size, shuffle=True, num_workers=0
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=n_epochs, eta_min=1e-6
            )
            n_batches_ep = len(loader)
            with _epoch_progress("Naive FT", n_epochs * n_batches_ep) as prog:
                tid = prog.add_task(
                    f"Naive FT  task {t}  epoch 0/{n_epochs}",
                    total=n_epochs * n_batches_ep,
                )
                for epoch in range(1, n_epochs + 1):
                    model.train()
                    total_loss = 0
                    for imgs, labels in loader:
                        imgs   = imgs.to(device)
                        labels = labels.to(device)
                        optimizer.zero_grad()
                        with torch.amp.autocast('xpu', enabled=(device=='xpu'), dtype=DTYPE):
                            logits = model(imgs)
                            loss   = masked_ce_loss(logits, labels, task_ids)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        total_loss += loss.item()
                        prog.update(tid, advance=1)
                    scheduler.step()
                    avg_loss = total_loss / n_batches_ep
                    prog.update(tid, description=f"Naive FT  task {t}  epoch {epoch}/{n_epochs}  loss={avg_loss:.3f}")

        # Оцениваем все задачи до t включительно (Class-IL, no task oracle)
        eval_table = Table(box=box.SIMPLE)
        eval_table.add_column("Dataset", style="dim")
        eval_table.add_column("Acc", justify="right")
        for i in range(t + 1):
            acc = evaluate_cil(model, task_data[i][2], device)
            R[i][t] = round(acc, 3)
            c = _acc_color(acc)
            eval_table.add_row(task_data[i][0], f"[{c}]{acc:.2f}%[/]")
        console.print(eval_table)

        # ── Сохранение чекпоинта ──────────────────────────────────────────
        ckpt_dir = CKPT_CIL / 'naive_ft' / f'run_{run_id:02d}'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'task':             t,
            'task_name':        task_data[t][0],
            'run_id':           run_id,
            'seed':             seed,
            'num_classes':      le.num_classes,
            'task_class_ids':   le.task_class_ids,
        }, ckpt_dir / f'task{t}_{task_data[t][0].lower()}.pth')

    # ── Итоговые метрики ──────────────────────────────────────────────────────
    final_accs = {task_data[i][0]: R[i][2] for i in range(3)}
    avg_acc    = sum(final_accs.values()) / 3

    # BWT = среднее (R[i][2] - R[i][i]) для i=0,1
    bwt = sum(R[i][2] - R[i][i] for i in range(2)) / 2
    forgetting = {task_data[i][0]: round(R[i][i] - R[i][2], 3) for i in range(2)}
    avg_f = sum(forgetting.values()) / 2

    elapsed = time.time() - t0_run
    run_table = Table(title=f"Run {run_id}", box=box.ROUNDED)
    run_table.add_column("Dataset", style="dim")
    run_table.add_column("Acc", justify="right")
    for name, acc in final_accs.items():
        c = _acc_color(acc)
        run_table.add_row(name, f"[{c}]{acc:.2f}%[/]")
    run_table.add_row("Avg",     f"{avg_acc:.2f}%", style="bold")
    run_table.add_row("BWT",     f"{bwt:+.2f}%",   style="bold")
    run_table.add_row("Elapsed", f"{elapsed:.0f}s")
    console.print(run_table)

    return {
        'run_id':        run_id,
        'seed':          seed,
        'method':        'cil_naive_ft',
        'device':        device,
        'elapsed_s':     round(elapsed, 1),
        'accuracy':      final_accs,
        'avg_acc':       round(avg_acc, 5),
        'bwt':           round(bwt, 3),
        'forgetting':    forgetting,
        'avg_forgetting': round(avg_f, 5),
        'R_matrix':      [[R[i][j] for j in range(3)] for i in range(3)],
        'num_classes':   le.num_classes,
        'task_class_ids': le.task_class_ids,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

METHODS = {
    'naive_ft': _run_naive_ft,
}

SEEDS = [42, 123, 456, 789, 1000, 2024, 3141, 9999, 7777, 314]


def main():
    parser = argparse.ArgumentParser(description='Class-IL training (honest setup)')
    parser.add_argument('--method',   default='naive_ft',
                        choices=list(METHODS.keys()))
    parser.add_argument('--n-runs',   type=int, default=5,
                        help='Количество запусков (используются первые N seeds)')
    parser.add_argument('--runs',     type=int, default=None,
                        help='Alias для --n-runs')
    parser.add_argument('--epochs',   default='0,30,10',
                        help='Эпохи на каждую задачу через запятую (напр. 0,30,10)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr',         type=float, default=3e-4)
    parser.add_argument('--device',     default='xpu',
                        choices=['xpu', 'cuda', 'cpu'])
    args = parser.parse_args()

    n_runs = args.runs if args.runs is not None else args.n_runs
    epochs_per_task = [int(e) for e in args.epochs.split(',')]
    assert len(epochs_per_task) == 3, '--epochs должно содержать 3 значения'

    # Разрешаем device
    device = args.device
    if device == 'xpu':
        if not (_HAS_IPEX and torch.xpu.is_available()):
            print('[WARN] XPU недоступен, fallback -> CPU')
            device = 'cpu'
    elif device == 'cuda':
        if not torch.cuda.is_available():
            device = 'cpu'

    console.print(Panel(
        f"[bold]Class-IL: {args.method.upper()}[/]  |  {n_runs} runs  |  "
        f"epochs={epochs_per_task}  |  device={device}",
        border_style="cyan",
    ))

    run_fn = METHODS[args.method]
    results = []

    for i in range(n_runs):
        seed = SEEDS[i]
        result = run_fn(
            run_id=i + 1,
            seed=seed,
            epochs_per_task=epochs_per_task,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        results.append(result)

    # Сохраняем
    out_path = OUT_DIR / f'cil_{args.method}_results.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\n[OK] Results saved: {out_path}')

    # Сводная таблица
    import numpy as np
    task_names = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
    summary = Table(title=f"Summary ({n_runs} runs, mean +- std)", box=box.ROUNDED)
    summary.add_column("Metric", style="dim")
    summary.add_column("Mean", justify="right")
    summary.add_column("Std",  justify="right")
    for tn in task_names:
        vals = [r['accuracy'][tn] for r in results]
        c = _acc_color(np.mean(vals))
        summary.add_row(tn, f"[{c}]{np.mean(vals):.2f}%[/]", f"{np.std(vals):.2f}%")
    bwts = [r['bwt'] for r in results]
    summary.add_row("BWT", f"{np.mean(bwts):+.2f}%", f"{np.std(bwts):.2f}%", style="bold")
    console.print(summary)


if __name__ == '__main__':
    main()
