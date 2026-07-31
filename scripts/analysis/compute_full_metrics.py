
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'mammoth_integration'))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from sklearn.metrics import f1_score

from src.models.convnext_model import TomatoConvNeXt
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.sgfr_leafnet_trainer import (
    _FlatDataset, TEST_TF, DTYPE,
)
from mammoth_integration.ease_convnext import TaskAdapterSet, register_adapter_hooks, remove_hooks

ADAPT_STAGES = (2, 3)
CKPT_S1 = ROOT / 'checkpoints' / 'stage1_tomato_leafnet'

# Load helpers

def _load_run_jsons(run_dir: Path) -> List[dict]:
    jsons = sorted(run_dir.glob('run_*_result.json'))
    results = []
    for p in jsons:
        with open(p) as f:
            results.append(json.load(f))
    return results


def _restore_le(le_state: dict) -> IncrementalLabelEncoder:
    le = IncrementalLabelEncoder(normalize=False)
    le.class_to_idx   = le_state['class_to_idx']
    le.idx_to_class   = {int(k): v for k, v in le_state['idx_to_class'].items()}
    le.num_classes    = le_state['num_classes']
    le.task_class_ids = le_state['task_class_ids']
    le.normalize      = le_state['normalize']
    return le


# Model loading

def _load_sgfr_model(state_dict: dict, num_classes: int, device: str) -> TomatoConvNeXt:
    model = TomatoConvNeXt(num_classes=num_classes, pretrained=False)
    state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model = model.to(DTYPE).to(device)
    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _tmp = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=_tmp, dtype=DTYPE)
        del _tmp
    model.eval()
    return model


def _load_ease_model(device: str) -> TomatoConvNeXt:
    """Load EASE backbone from Stage-1 checkpoint."""
    ckpt_candidates = sorted(CKPT_S1.glob('*_best.pth'))
    if not ckpt_candidates:
        ckpt_candidates = sorted(CKPT_S1.glob('*.pth'))
    ckpt = torch.load(str(ckpt_candidates[-1]), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)

    model = TomatoConvNeXt(num_classes=11, pretrained=False)
    model_state = model.state_dict()
    filtered = {k: v for k, v in state.items()
                if k in model_state and v.shape == model_state[k].shape}
    model.load_state_dict(filtered, strict=False)
    model = model.to(device)
    model.model.convnext.requires_grad_(False)

    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _tmp = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=_tmp, dtype=DTYPE)
        del _tmp
        model.model.convnext.requires_grad_(False)
    model.eval()
    return model


def _load_ease_adapters(
    adapter_states: List[OrderedDict],
    bottleneck_dim: int = 64,
) -> List[TaskAdapterSet]:
    adapter_sets = []
    for state in adapter_states:
        ada = TaskAdapterSet(adapt_stages=ADAPT_STAGES, bottleneck_dim=bottleneck_dim)
        ada.load_state_dict(state)
        ada.eval()
        adapter_sets.append(ada)
    return adapter_sets


# Predictions

@torch.no_grad()
def _collect_preds_sgfr(
    model: TomatoConvNeXt,
    task_test_cache: Dict[int, List],
    device: str,
    batch_size: int = 64,
) -> Tuple[Dict[int, Tuple[List, List]], List, List]:
    """Returns (per_task_preds, all_true, all_pred)."""
    per_task: Dict[int, Tuple[List, List]] = {}
    all_true, all_pred = [], []
    model.eval()

    for i in sorted(task_test_cache.keys()):
        samples = task_test_cache[i]
        if not samples:
            per_task[i] = ([], [])
            continue

        loader = DataLoader(
            _FlatDataset(samples, TEST_TF),
            batch_size=batch_size, shuffle=False, num_workers=0,
        )
        y_true, y_pred = [], []
        for imgs, labels in loader:
            imgs = imgs.to(device)
            with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                logits = model(imgs)
            preds = logits.argmax(1).cpu().tolist()
            y_true.extend(labels.tolist())
            y_pred.extend(preds)

        per_task[i] = (y_true, y_pred)
        all_true.extend(y_true)
        all_pred.extend(y_pred)

    return per_task, all_true, all_pred


@torch.no_grad()
def _collect_preds_ease(
    model: TomatoConvNeXt,
    task_adapter_sets: List[TaskAdapterSet],
    task_prototypes: List[Dict[int, torch.Tensor]],
    task_test_cache: Dict[int, List],
    device: str,
    batch_size: int = 64,
) -> Tuple[Dict[int, Tuple[List, List]], List, List]:
    """Returns (per_task_preds, all_true, all_pred). Batch-streaming, no full RAM cache."""
    per_task: Dict[int, Tuple[List, List]] = {}
    all_true, all_pred = [], []
    model.eval()

    # Pre-build proto matrices (small)
    proto_data = []
    for protos in task_prototypes:
        if not protos:
            proto_data.append(None)
            continue
        class_ids    = sorted(protos.keys())
        proto_matrix = torch.stack([protos[c] for c in class_ids]).float()
        proto_data.append((class_ids, proto_matrix))

    for i in sorted(task_test_cache.keys()):
        samples = task_test_cache[i]
        if not samples:
            per_task[i] = ([], [])
            continue

        N = len(samples)
        best_sims  = torch.full((N,), float('-inf'))
        best_preds = torch.zeros(N, dtype=torch.long)
        all_labels_t = torch.zeros(N, dtype=torch.long)

        loader = DataLoader(
            _FlatDataset(samples, TEST_TF),
            batch_size=batch_size, shuffle=False, num_workers=0,
        )

        offset = 0
        for imgs, labels in loader:
            bsz = imgs.shape[0]
            all_labels_t[offset:offset + bsz] = labels

            batch_best_sims  = torch.full((bsz,), float('-inf'))
            batch_best_preds = torch.zeros(bsz, dtype=torch.long)

            for adapter_set, pd in zip(task_adapter_sets, proto_data):
                if pd is None:
                    continue
                class_ids, proto_matrix = pd

                adapter_set.to(device)
                hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)
                adapter_set.eval()
                try:
                    batch_dev = imgs.to(device)
                    with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                        out = model.model.convnext(pixel_values=batch_dev)
                    feat = F.normalize(out.pooler_output.float(), dim=1).cpu()
                finally:
                    remove_hooks(hooks)

                sims             = feat @ proto_matrix.T
                best_sim_t, bidx = sims.max(dim=1)
                best_class_t     = torch.tensor([class_ids[k] for k in bidx.tolist()])

                mask = best_sim_t > batch_best_sims
                batch_best_sims[mask]  = best_sim_t[mask]
                batch_best_preds[mask] = best_class_t[mask]

            best_sims[offset:offset + bsz]  = batch_best_sims
            best_preds[offset:offset + bsz] = batch_best_preds
            offset += bsz

        y_true = all_labels_t.tolist()
        y_pred = best_preds.tolist()
        per_task[i] = (y_true, y_pred)
        all_true.extend(y_true)
        all_pred.extend(y_pred)

    return per_task, all_true, all_pred


# F1 computation

def _compute_macro_f1_per_task(
    per_task_preds: Dict[int, Tuple[List, List]],
    task_class_ids: List[List[int]],
    task_names: List[str],
) -> Dict[str, float]:
    """Per-task Macro F1: evaluated only on classes of that task."""
    results = {}
    for i, name in enumerate(task_names):
        if i not in per_task_preds:
            continue
        y_true, y_pred = per_task_preds[i]
        if not y_true:
            continue
        task_ids = set(task_class_ids[i])
        # Filter to samples whose true label belongs to this task
        mask = [j for j, t in enumerate(y_true) if t in task_ids]
        yt = [y_true[j] for j in mask]
        yp = [y_pred[j] for j in mask]
        f1 = f1_score(yt, yp, labels=list(task_ids), average='macro', zero_division=0)
        results[name] = round(f1 * 100, 2)
    return results


def _compute_overall_macro_f1(all_true: List, all_pred: List) -> float:
    """Overall Macro F1 across all 88 classes."""
    return round(f1_score(all_true, all_pred, average='macro', zero_division=0) * 100, 2)


# Class Coverage Score

def _compute_ccs(buffer_state: dict, budget_per_class: int) -> float:
    """
    CCS = (1/|C|) * sum_c |M_c| / b_c^target
    """
    buf = buffer_state.get('buffer', {})
    if not buf:
        return 0.0
    scores = []
    for _, entry in buf.items():
        feats = entry['features']
        actual = feats.shape[0] if hasattr(feats, 'shape') else len(feats)
        scores.append(min(1.0, actual / budget_per_class))
    return round(sum(scores) / len(scores), 4) if scores else 0.0


# Per-method processing

def _process_sgfr_runs(
    run_dir: Path,
    device: str,
    compute_f1: bool,
) -> dict:
    """Load all SGFR runs, compute F1 and CCS, aggregate."""
    run_jsons = _load_run_jsons(run_dir)
    if not run_jsons:
        print(f'  [WARN] No run JSONs found in {run_dir}')
        return {}

    # Read agg JSON for already-computed metrics
    agg_files = list(run_dir.glob('*_results.json'))
    if agg_files:
        with open(agg_files[0]) as f:
            agg = json.load(f)
    else:
        agg = {}

    f1_per_task_runs:  List[Dict[str, float]] = []
    overall_f1_runs:   List[float]            = []
    ccs_runs:          List[float]            = []

    for r in run_jsons:
        run_id = r['run_id']
        budget = r.get('budget', 50)

        resume_path = run_dir / 'checkpoints' / f'run_{run_id:02d}' / 'sgfr_resume.pt'
        if not resume_path.exists():
            print(f'  [WARN] No resume checkpoint for run {run_id}: {resume_path}')
            continue

        checkpoint = torch.load(str(resume_path), map_location='cpu', weights_only=False)
        le = _restore_le(checkpoint['le'])
        task_names = checkpoint['task_names']
        cache_raw  = checkpoint['task_test_cache']
        task_test_cache = {int(k): v for k, v in cache_raw.items()}

        # CCS
        buf_state = checkpoint.get('buffer', {})
        ccs = _compute_ccs(buf_state, budget)
        ccs_runs.append(ccs)

        if not compute_f1:
            continue

        print(f'  Run {run_id}: loading model + computing F1...')
        model = _load_sgfr_model(
            checkpoint['model_state_dict'],
            num_classes=le.num_classes,
            device=device,
        )

        per_task_preds, all_true, all_pred = _collect_preds_sgfr(
            model, task_test_cache, device
        )

        f1_per_task = _compute_macro_f1_per_task(
            per_task_preds, le.task_class_ids, task_names
        )
        f1_overall  = _compute_overall_macro_f1(all_true, all_pred)
        f1_per_task_runs.append(f1_per_task)
        overall_f1_runs.append(f1_overall)

        del model

    import statistics as stats

    # avg_forgetting: aggregate from per-run results (not in summary JSON)
    fm_vals = [r.get('avg_forgetting') for r in run_jsons if r.get('avg_forgetting') is not None]
    fm_agg  = {'mean': round(stats.mean(fm_vals), 3),
               'std':  round(stats.stdev(fm_vals), 3) if len(fm_vals) > 1 else 0.0} if fm_vals else None

    result = {
        'faa':          agg.get('avg_acc', {}),
        'bwt':          agg.get('bwt', {}),
        'forgetting':   fm_agg,
        'plasticity':   agg.get('plasticity_per_task', {}),
        'per_task_acc': agg.get('per_task', {}),
        'ccs': {
            'mean': round(stats.mean(ccs_runs), 4) if ccs_runs else None,
            'std':  round(stats.stdev(ccs_runs), 4) if len(ccs_runs) > 1 else 0.0,
        },
    }
    if overall_f1_runs:
        result['macro_f1_overall'] = {
            'mean': round(stats.mean(overall_f1_runs), 2),
            'std':  round(stats.stdev(overall_f1_runs), 2) if len(overall_f1_runs) > 1 else 0.0,
        }
    if f1_per_task_runs:
        all_task_names = list(f1_per_task_runs[0].keys())
        result['macro_f1_per_task'] = {
            name: {
                'mean': round(stats.mean([r[name] for r in f1_per_task_runs if name in r]), 2),
                'std':  round(stats.stdev([r[name] for r in f1_per_task_runs if name in r]), 2)
                        if len([r for r in f1_per_task_runs if name in r]) > 1 else 0.0,
            }
            for name in all_task_names
        }

    return result


def _process_ease_runs(
    run_dir: Path,
    device: str,
    compute_f1: bool,
) -> dict:
    """Load all EASE runs, compute F1, aggregate."""
    run_jsons = _load_run_jsons(run_dir)
    if not run_jsons:
        print(f'  [WARN] No run JSONs found in {run_dir}')
        return {}

    agg_files = list(run_dir.glob('*_results.json'))
    if agg_files:
        with open(agg_files[0]) as f:
            agg = json.load(f)
    else:
        agg = {}

    overall_f1_runs:  List[float]            = []
    f1_per_task_runs: List[Dict[str, float]] = []

    for r in run_jsons:
        run_id     = r['run_id']
        bottleneck = r.get('bottleneck', 64)
        resume_path = run_dir / 'checkpoints' / f'run_{run_id:02d}' / 'ease_resume.pt'
        if not resume_path.exists():
            print(f'  [WARN] No resume checkpoint for run {run_id}: {resume_path}')
            continue

        checkpoint = torch.load(str(resume_path), map_location='cpu', weights_only=False)
        le         = _restore_le(checkpoint['le'])
        task_names = checkpoint['task_names']
        cache_raw  = checkpoint['task_test_cache']
        task_test_cache = {int(k): v for k, v in cache_raw.items()}

        if not compute_f1:
            continue

        print(f'  Run {run_id}: loading model + computing F1...')
        model = _load_ease_model(device)

        adapter_sets = _load_ease_adapters(checkpoint['adapter_states'], bottleneck)
        prototypes   = checkpoint['prototype_states']

        per_task_preds, all_true, all_pred = _collect_preds_ease(
            model, adapter_sets, prototypes, task_test_cache, device
        )

        f1_per_task = _compute_macro_f1_per_task(
            per_task_preds, le.task_class_ids, task_names
        )
        f1_overall  = _compute_overall_macro_f1(all_true, all_pred)
        f1_per_task_runs.append(f1_per_task)
        overall_f1_runs.append(f1_overall)

        del model

    import statistics as stats

    # avg_forgetting: aggregate from per-run results
    fm_vals = [r.get('avg_forgetting') for r in run_jsons if r.get('avg_forgetting') is not None]
    fm_agg  = {'mean': round(stats.mean(fm_vals), 3),
               'std':  round(stats.stdev(fm_vals), 3) if len(fm_vals) > 1 else 0.0} if fm_vals else None

    result = {
        'faa':          agg.get('avg_acc', {}),
        'bwt':          agg.get('bwt', {}),
        'forgetting':   fm_agg,
        'per_task_acc': agg.get('per_task', {}),
    }
    if overall_f1_runs:
        result['macro_f1_overall'] = {
            'mean': round(stats.mean(overall_f1_runs), 2),
            'std':  round(stats.stdev(overall_f1_runs), 2) if len(overall_f1_runs) > 1 else 0.0,
        }
    if f1_per_task_runs:
        all_task_names = list(f1_per_task_runs[0].keys())
        result['macro_f1_per_task'] = {
            name: {
                'mean': round(stats.mean([r[name] for r in f1_per_task_runs if name in r]), 2),
                'std':  round(stats.stdev([r[name] for r in f1_per_task_runs if name in r]), 2)
                        if len([r for r in f1_per_task_runs if name in r]) > 1 else 0.0,
            }
            for name in all_task_names
        }

    return result


# Output table

def _fmt(val, pct=True) -> str:
    if val is None:
        return '  N/A  '
    if isinstance(val, dict):
        m, s = val.get('mean'), val.get('std', 0)
        if m is None:
            return '  N/A  '
        suffix = '%' if pct else ''
        return f'{m:6.2f}{suffix} ±{s:.1f}'
    suffix = '%' if pct else ''
    return f'{val:6.2f}{suffix}'


def _print_summary(methods: Dict[str, dict]) -> None:
    header = f"{'Method':<35} {'FAA':>12} {'BWT':>12} {'FM':>12} {'MacroF1':>12} {'CCS':>8}"
    print('\n' + '='*85)
    print('  CONTINUAL LEARNING METRICS SUMMARY')
    print('='*85)
    print(header)
    print('-'*85)
    for name, d in methods.items():
        faa   = _fmt(d.get('faa'))
        bwt   = _fmt(d.get('bwt'))
        fm    = _fmt(d.get('forgetting'))
        f1    = _fmt(d.get('macro_f1_overall'))
        ccs_v = d.get('ccs')
        ccs   = _fmt(ccs_v, pct=False) if ccs_v and ccs_v.get('mean') else '  N/A  '
        print(f'  {name:<33} {faa:>12} {bwt:>12} {fm:>12} {f1:>12} {ccs:>8}')
    print('='*85)

    # Per-task Macro F1 breakdown
    has_f1 = any('macro_f1_per_task' in d for d in methods.values())
    if not has_f1:
        return

    task_names = None
    for d in methods.values():
        if 'macro_f1_per_task' in d:
            task_names = list(d['macro_f1_per_task'].keys())
            break

    print('\n  PER-TASK MACRO F1:')
    header2 = f"  {'Task':<14}" + ''.join(f'{m[:12]:>16}' for m in methods)
    print(header2)
    print('  ' + '-' * (14 + 16 * len(methods)))
    for t in task_names:
        row = f"  {t:<14}"
        for d in methods.values():
            pt = d.get('macro_f1_per_task', {}).get(t)
            row += f"  {_fmt(pt):>14}"
        print(row)
    print()


# Main

def main():
    parser = argparse.ArgumentParser(description='Compute full CL metrics for paper table')
    parser.add_argument('--sgfr',    type=Path, default=None,
                        help='Path to SGFR run dir (e.g. reports/runs/sgfr_leafnet_psize)')
    parser.add_argument('--sgfr-a',  type=Path, default=None, dest='sgfr_a',
                        help='Path to SGFR-A run dir')
    parser.add_argument('--ease',    type=Path, default=None,
                        help='Path to EASE run dir')
    parser.add_argument('--device',  type=str,  default='xpu',
                        help='Device for model inference (xpu/cpu)')
    parser.add_argument('--no-f1',   action='store_true',
                        help='Skip F1 computation (only read existing JSON metrics)')
    parser.add_argument('--out',     type=Path, default=None,
                        help='Save full metrics JSON to this path')
    args = parser.parse_args()

    # Default paths if not specified
    runs_base = ROOT / 'reports' / 'runs'
    if args.sgfr   is None: args.sgfr   = runs_base / 'sgfr_leafnet_psize'
    if args.sgfr_a is None: args.sgfr_a = runs_base / 'sgfr_leafnet_psize_adaptK_projG_wReplay'
    if args.ease   is None: args.ease   = runs_base / 'ease_leafnet_b64'

    device = args.device
    compute_f1 = not args.no_f1

    if compute_f1:
        print(f'Computing Macro F1 via model re-evaluation on device={device}')
        print('(Use --no-f1 to skip this step and only read JSON metrics)')
    else:
        print('Skipping F1 computation (--no-f1). Reading JSON metrics only.')

    all_metrics: Dict[str, dict] = {}

    if args.sgfr.exists():
        print(f'\nProcessing SGFR: {args.sgfr}')
        all_metrics['SGFR'] = _process_sgfr_runs(args.sgfr, device, compute_f1)

    if args.sgfr_a.exists():
        print(f'\nProcessing SGFR-A: {args.sgfr_a}')
        all_metrics['SGFR-A'] = _process_sgfr_runs(args.sgfr_a, device, compute_f1)

    if args.ease.exists():
        print(f'\nProcessing EASE: {args.ease}')
        all_metrics['EASE'] = _process_ease_runs(args.ease, device, compute_f1)

    _print_summary(all_metrics)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(all_metrics, f, indent=2, ensure_ascii=False)
        print(f'Full metrics saved to {args.out}')


if __name__ == '__main__':
    main()
