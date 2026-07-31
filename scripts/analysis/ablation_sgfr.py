
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.trainers.sgfr_leafnet_trainer import run_sgfr_leafnet


BASELINE = dict(
    budget        = 50,
    k_star        = 5,
    replay_ratio  = 0.3,
    lambda_replay = 2.0,
    psize         = True,
    strategy      = 'sgfr',
    n_epochs      = 10,
    batch_size    = 64,
    lr            = 3e-4,
    imagenet_only = True,
    replay_balance = 'task',
)

BASELINE_RUN_DIR = ROOT / 'reports' / 'runs' / 'sgfr_leafnet_psize_imgnet'

SWEEP_GRID: Dict[str, List[Any]] = {
    'k_star':        [1, 2, 5, 10, 20],
    'replay_ratio':  [0.1, 0.2, 0.3, 0.5, 0.7],
    'lambda_replay': [0.5, 1.0, 2.0, 5.0],
    'budget':        [10, 20, 50, 100],
    'strategy':      ['sgfr', 'kcenter', 'random', 'spectral_weighted'],
    'psize':         [True, False],
}

BASELINE_VALUES: Dict[str, Any] = {k: BASELINE[k] for k in SWEEP_GRID}

DEFAULT_N_RUNS: Dict[str, int] = {
    'k_star':        1,
    'replay_ratio':  1,
    'lambda_replay': 1,
    'budget':        1,
    'strategy':      3,
    'psize':         3,
}

APPROX_MIN_PER_RUN = 10


# Helpers

def _val_to_str(v: Any) -> str:
    """Converts a value to a directory-safe string."""
    if isinstance(v, float):
        return str(v).replace('.', '_')
    return str(v)


def _stats(xs: List[float]) -> Dict[str, float]:
    n    = len(xs)
    mean = sum(xs) / n
    std  = math.sqrt(sum((x - mean) ** 2 for x in xs) / max(n - 1, 1))
    return {'mean': round(mean, 4), 'std': round(std, 4), 'n': n}


def _baseline_run_jsons() -> List[Path]:
    return sorted(BASELINE_RUN_DIR.glob('run_*_result.json'))


def _load_baseline_runs(param: str, value: Any) -> Optional[List[dict]]:
    if value != BASELINE_VALUES.get(param):
        return None
    run_jsons = _baseline_run_jsons()
    if not run_jsons:
        return None
    results = []
    for p in run_jsons:
        with open(p, encoding='utf-8') as f:
            results.append(json.load(f))
    return results


def _run_one(
    param_name: str,
    param_value: Any,
    run_id: int,
    seed: int,
    cfg: dict,
    out_dir: Path,
    device: str,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f'run_{run_id:02d}_result.json'

    result = run_sgfr_leafnet(
        run_id        = run_id,
        seed          = seed,
        budget        = cfg['budget'],
        n_epochs      = cfg['n_epochs'],
        batch_size    = cfg['batch_size'],
        lr            = cfg['lr'],
        replay_ratio  = cfg['replay_ratio'],
        lambda_replay = cfg['lambda_replay'],
        device        = device,
        psize         = cfg['psize'],
        k_star        = cfg['k_star'],
        strategy      = cfg['strategy'],
        imagenet_only  = cfg['imagenet_only'],
        replay_balance = cfg['replay_balance'],
        save_dir          = None,
        resume            = False,
        save_checkpoints  = False,
    )

    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f'  Saved: {result_path}')
    return result


def _aggregate_param(
    param_name: str,
    values: List[Any],
    ablation_dir: Path,
    n_runs: int,
) -> dict:
    summary: Dict[str, Any] = {
        'param': param_name,
        'baseline_value': BASELINE_VALUES.get(param_name),
        'values': {},
    }

    for v in values:
        val_dir = ablation_dir / param_name / f'val_{_val_to_str(v)}'

        run_jsons: List[Path] = []
        if v == BASELINE_VALUES.get(param_name):
            run_jsons = _baseline_run_jsons()
        if not run_jsons:
            run_jsons = sorted(val_dir.glob('run_*_result.json'))

        if not run_jsons:
            print(f'  [WARN] No results found for {param_name}={v}')
            continue

        accs, bwts, forgettings = [], [], []
        for p in run_jsons:
            with open(p, encoding='utf-8') as f:
                r = json.load(f)
            accs.append(r['avg_acc'])
            bwts.append(r['bwt'])
            forgettings.append(r.get('avg_forgetting', 0.0))

        summary['values'][str(v)] = {
            'avg_acc':        _stats(accs),
            'bwt':            _stats(bwts),
            'avg_forgetting': _stats(forgettings),
        }

    return summary


# Main sweep

def _print_dry_run(params: List[str], n_runs_override: Optional[int], device: str) -> None:
    print('\n=== SGFR Ablation Study — Dry Run Plan ===\n')
    total_new_runs = 0
    rows = []
    bl_runs = len(_baseline_run_jsons())
    for param in params:
        values = SWEEP_GRID[param]
        n_runs = n_runs_override or DEFAULT_N_RUNS[param]
        for v in values:
            is_baseline = (v == BASELINE_VALUES.get(param))
            if is_baseline and bl_runs:
                new_runs = 0
                note = f'baseline reuse ({bl_runs} runs)'
            else:
                new_runs = n_runs
                total_new_runs += n_runs
                note = ''
            rows.append((param, str(v), new_runs, note))

    col_w = [14, 10, 10, 30]
    header = ['Param', 'Value', 'New runs', 'Note']
    sep = '  '.join('-' * w for w in col_w)
    print('  '.join(h.ljust(w) for h, w in zip(header, col_w)))
    print(sep)
    for row in rows:
        print('  '.join(str(c).ljust(w) for c, w in zip(row, col_w)))

    est_h = total_new_runs * APPROX_MIN_PER_RUN / 60
    print(f'\n  Total new runs: {total_new_runs}')
    print(f'  Estimated time: ~{est_h:.1f} h on XPU ({APPROX_MIN_PER_RUN} min/run)')
    print(f'  Device: {device}')
    print()


def run_ablation(
    params:          List[str],
    n_runs_override: Optional[int],
    ablation_dir:    Path,
    device:          str,
    resume:          bool,
) -> None:
    ablation_dir.mkdir(parents=True, exist_ok=True)

    for param in params:
        values = SWEEP_GRID[param]
        n_runs = n_runs_override or DEFAULT_N_RUNS[param]
        print(f'\n{"─"*60}')
        print(f'Sweeping: {param}  values={values}  n_runs={n_runs}')
        print(f'{"─"*60}')

        for v in values:
            val_str = _val_to_str(v)
            val_dir = ablation_dir / param / f'val_{val_str}'

            # Baseline reuse
            bl_results = _load_baseline_runs(param, v)
            if bl_results is not None:
                print(f'  [{param}={v}] Using {len(bl_results)} existing baseline runs — skipping.')
                continue

            cfg = dict(BASELINE)
            if param == 'psize':
                cfg['psize'] = v
            elif param == 'strategy':
                cfg['strategy'] = v
            else:
                cfg[param] = v

            seeds = [42 + i * 17 for i in range(n_runs)]

            for run_idx, seed in enumerate(seeds, start=1):
                result_path = val_dir / f'run_{run_idx:02d}_result.json'
                if resume and result_path.exists():
                    print(f'  [{param}={v}] run {run_idx}/{n_runs} — already done, skipping.')
                    continue
                print(f'  [{param}={v}] run {run_idx}/{n_runs} (seed={seed})...')
                _run_one(param, v, run_idx, seed, cfg, val_dir, device)

        # Aggregation
        summary = _aggregate_param(param, values, ablation_dir, n_runs)
        summary_path = ablation_dir / f'ablation_{param}_summary.json'
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f'\n  Summary saved: {summary_path}')


# CLI

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='One-factor-at-a-time ablation sweep for SGFR',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--params', nargs='+',
        choices=list(SWEEP_GRID.keys()),
        default=list(SWEEP_GRID.keys()),
        help='Hyperparameters to sweep',
    )
    parser.add_argument(
        '--values', nargs='+', default=None,
        help='Restrict sweep to these specific values (only for single --params)',
    )
    parser.add_argument(
        '--n-runs', type=int, default=None,
        help='Runs per ablation point (overrides defaults per param)',
    )
    parser.add_argument('--device', default='xpu', help='xpu | cuda | cpu')
    parser.add_argument(
        '--out', type=Path,
        default=ROOT / 'reports' / 'ablation',
        help='Root output directory',
    )
    parser.add_argument('--dry-run', action='store_true',
                        help='Print plan and exit without training')
    parser.add_argument('--resume', action='store_true',
                        help='Skip runs whose result JSON already exists')
    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    args = _parse_args()

    if args.dry_run:
        _print_dry_run(args.params, args.n_runs, args.device)
        return

    run_ablation(
        params          = args.params,
        n_runs_override = args.n_runs,
        ablation_dir    = args.out,
        device          = args.device,
        resume          = args.resume,
    )
    print('\nAblation sweep complete.')


if __name__ == '__main__':
    main()
