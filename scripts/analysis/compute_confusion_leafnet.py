
from __future__ import annotations

import argparse
import glob as glob_module
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex  # noqa: F401
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.models.convnext_model import TomatoConvNeXt
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.sgfr_leafnet_trainer import _FlatDataset, TEST_TF, DTYPE


def _restore_le(le_state: dict) -> IncrementalLabelEncoder:
    le = IncrementalLabelEncoder(normalize=False)
    le.class_to_idx   = le_state['class_to_idx']
    le.idx_to_class   = {int(k): v for k, v in le_state['idx_to_class'].items()}
    le.num_classes    = le_state['num_classes']
    le.task_class_ids = le_state['task_class_ids']
    return le


def load_resume_checkpoint(
    resume_path: Path,
    device: str,
) -> Tuple[TomatoConvNeXt, IncrementalLabelEncoder, Dict[int, List], List[str]]:
    checkpoint = torch.load(str(resume_path), map_location='cpu', weights_only=False)

    le         = _restore_le(checkpoint['le'])
    task_names = checkpoint['task_names']
    cache_raw  = checkpoint['task_test_cache']
    task_test_cache = {int(k): v for k, v in cache_raw.items()}

    sd = {k.replace('_orig_mod.', ''): v
          for k, v in checkpoint['model_state_dict'].items()}
    model = TomatoConvNeXt(num_classes=le.num_classes, pretrained=False)
    model.load_state_dict(sd, strict=False)
    model = model.to(DTYPE).to(device)
    model.eval()

    if _HAS_IPEX and device == 'xpu':
        model = ipex.optimize(model, dtype=DTYPE)

    return model, le, task_test_cache, task_names


@torch.no_grad()
def collect_predictions_for_tasks(
    model:           TomatoConvNeXt,
    task_test_cache: Dict[int, List],
    task_indices:    List[int],
    device:          str,
    batch_size:      int = 64,
    save_confidence: bool = False,
) -> Dict[int, Tuple[List[int], List[int], Optional[List[float]]]]:
    results: Dict[int, Tuple[List[int], List[int], Optional[List[float]]]] = {}
    model.eval()

    for i in sorted(task_indices):
        samples = task_test_cache.get(i, [])
        if not samples:
            results[i] = ([], [], [])
            continue

        loader = DataLoader(
            _FlatDataset(samples, TEST_TF),
            batch_size=batch_size, shuffle=False, num_workers=0,
        )

        y_true, y_pred, confidences = [], [], []
        for imgs, labels in loader:
            imgs = imgs.to(device)
            with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                logits = model(imgs)
            probs = torch.softmax(logits.float(), dim=1)
            preds = probs.argmax(1).cpu().tolist()
            conf  = probs.max(1).values.cpu().tolist()
            y_true.extend(labels.tolist())
            y_pred.extend(preds)
            confidences.extend(conf)

        results[i] = (y_true, y_pred, confidences if save_confidence else None)

    return results


# Confusion matrix

def get_class_info_for_task(
    le:         IncrementalLabelEncoder,
    task_idx:   int,
    short:      bool = True,
) -> Tuple[List[int], List[str]]:
    class_ids = le.task_class_ids[task_idx]
    names = []
    for cid in class_ids:
        name = le.idx_to_class.get(cid, str(cid))
        if short and '__' in name:
            name = name.split('__', 1)[1]
        names.append(name.replace('_', ' '))
    return class_ids, names


def build_confusion_matrix(
    y_true:      List[int],
    y_pred:      List[int],
    class_ids:   List[int],
    normalize:   str = 'true',    # 'true' | 'pred' | 'all' | None
) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    if normalize == 'true':
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm.astype(float), row_sums,
                       out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    elif normalize == 'pred':
        col_sums = cm.sum(axis=0, keepdims=True)
        cm = np.divide(cm.astype(float), col_sums,
                       out=np.zeros_like(cm, dtype=float), where=col_sums != 0)
    elif normalize == 'all':
        total = cm.sum()
        cm = cm.astype(float) / total if total else cm.astype(float)
    return cm


def save_confusion_matrix_plot(
    cm:          np.ndarray,
    class_names: List[str],
    out_path:    Path,
    title:       str = 'Confusion Matrix',
    figsize:     Tuple[int, int] = (12, 10),
    dpi:         int = 200,
    is_normalized: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = '.2f' if is_normalized else 'd'

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor='gray',
        ax=ax, cbar_kws={'shrink': 0.8},
    )
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title(title, fontsize=14, pad=12)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


def save_confidence_histogram(
    confidences: List[float],
    out_path: Path,
    title: str = 'Max Softmax Confidence Distribution',
    dpi: int = 150,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(confidences, bins=50, color='steelblue', edgecolor='white', alpha=0.85)
    ax.axvline(0.5, color='red', linestyle='--', linewidth=1.5, label='threshold=0.5')
    low_conf = sum(1 for c in confidences if c < 0.5) / len(confidences) * 100
    ax.set_xlabel('Max Softmax Probability', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(f'{title}\n({low_conf:.1f}% samples below 0.5)', fontsize=12)
    ax.legend()
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


# CLI

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Confusion matrices for SGFR CIL model on LeafNet',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--resume', type=Path,
                        help='Path to a single sgfr_resume.pt')
    source.add_argument('--run-glob', type=str,
                        help='Glob pattern for multiple sgfr_resume.pt files '
                             '(averaged CM). Quote the pattern to prevent shell expansion.')
    parser.add_argument('--tasks', type=int, nargs='+',
                        help='Task indices to evaluate (e.g. --tasks 0 1 2)')
    parser.add_argument('--all-tasks', action='store_true',
                        help='Evaluate all tasks present in task_test_cache')
    parser.add_argument('--device', default='xpu', help='xpu | cuda | cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument(
        '--normalize', default='true',
        choices=['true', 'pred', 'all', 'none'],
        help='CM normalization: true=row(recall), pred=col(precision), all, none',
    )
    parser.add_argument(
        '--out', type=Path,
        default=ROOT / 'reports' / 'ablation' / 'confusion_matrices',
        help='Output directory',
    )
    parser.add_argument('--save-confidence', action='store_true',
                        help='Also save max softmax confidence histogram (open-set proxy)')
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    args = _parse_args()

    if args.resume:
        resume_paths = [args.resume]
        averaged = False
    else:
        resume_paths = sorted(Path(p) for p in glob_module.glob(args.run_glob))
        if not resume_paths:
            print(f'[ERROR] No files matched: {args.run_glob}')
            sys.exit(1)
        averaged = len(resume_paths) > 1
        print(f'Found {len(resume_paths)} checkpoints to average.')

    normalize = None if args.normalize == 'none' else args.normalize
    args.out.mkdir(parents=True, exist_ok=True)

    first_model, le, first_cache, task_names = load_resume_checkpoint(
        resume_paths[0], args.device
    )

    task_indices: List[int]
    if args.all_tasks:
        task_indices = sorted(first_cache.keys())
    elif args.tasks:
        task_indices = args.tasks
    else:
        print('[ERROR] Specify --tasks or --all-tasks')
        sys.exit(1)

    print(f'Tasks to evaluate: {task_indices}')

    # {task_idx: np.ndarray [n_classes, n_classes]}
    cm_accum: Dict[int, np.ndarray] = {}
    class_ids_per_task: Dict[int, List[int]] = {}
    class_names_per_task: Dict[int, List[str]] = {}
    all_confidences: Dict[int, List[float]] = {}

    for ckpt_idx, resume_path in enumerate(resume_paths):
        print(f'\nCheckpoint {ckpt_idx + 1}/{len(resume_paths)}: {resume_path}')
        if ckpt_idx == 0:
            model, _, cache, _ = first_model, le, first_cache, task_names
        else:
            model, _, cache, _ = load_resume_checkpoint(resume_path, args.device)

        preds = collect_predictions_for_tasks(
            model, cache, task_indices, args.device,
            batch_size=args.batch_size,
            save_confidence=args.save_confidence,
        )

        for task_idx in task_indices:
            y_true, y_pred, conf = preds[task_idx]
            if not y_true:
                print(f'  [WARN] Task {task_idx}: no test samples.')
                continue

            cids, cnames = get_class_info_for_task(le, task_idx, short=True)
            class_ids_per_task[task_idx]   = cids
            class_names_per_task[task_idx] = cnames

            cm_raw = confusion_matrix(y_true, y_pred, labels=cids)
            if task_idx not in cm_accum:
                cm_accum[task_idx] = np.zeros_like(cm_raw, dtype=np.int64)
            cm_accum[task_idx] += cm_raw

            if conf is not None:
                all_confidences[task_idx] = conf

    for task_idx, cm_raw in cm_accum.items():
        cids   = class_ids_per_task[task_idx]
        cnames = class_names_per_task[task_idx]
        task_name = task_names[task_idx] if task_idx < len(task_names) else f'task{task_idx}'
        tag = 'averaged' if averaged else 'single'

        npy_path = args.out / f'task{task_idx}_{task_name.lower()}_cm_{tag}.npy'
        np.save(str(npy_path), cm_raw)
        print(f'  Saved raw CM: {npy_path}')

        if normalize:
            if normalize == 'true':
                row_sums = cm_raw.sum(axis=1, keepdims=True)
                cm_plot = np.divide(cm_raw.astype(float), row_sums,
                                    out=np.zeros_like(cm_raw, dtype=float),
                                    where=row_sums != 0)
            elif normalize == 'pred':
                col_sums = cm_raw.sum(axis=0, keepdims=True)
                cm_plot = np.divide(cm_raw.astype(float), col_sums,
                                    out=np.zeros_like(cm_raw, dtype=float),
                                    where=col_sums != 0)
            else:
                total = cm_raw.sum()
                cm_plot = cm_raw.astype(float) / total if total else cm_raw.astype(float)
            is_norm = True
        else:
            cm_plot = cm_raw
            is_norm = False

        png_path = args.out / f'task{task_idx}_{task_name.lower()}_cm_{tag}.png'
        n_runs_label = f' (n={len(resume_paths)} runs avg)' if averaged else ''
        save_confusion_matrix_plot(
            cm_plot, cnames,
            out_path=png_path,
            title=f'SGFR — {task_name} Confusion Matrix{n_runs_label}',
            figsize=(max(8, len(cnames)), max(7, len(cnames) - 1)),
            is_normalized=is_norm,
        )

        if args.save_confidence and task_idx in all_confidences:
            conf_path = args.out / f'task{task_idx}_{task_name.lower()}_confidence.png'
            save_confidence_histogram(
                all_confidences[task_idx], conf_path,
                title=f'SGFR — {task_name} Max Softmax Confidence',
            )

    print('\nDone.')


if __name__ == '__main__':
    main()
