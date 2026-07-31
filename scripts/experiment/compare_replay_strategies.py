
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    import torch
    _HAS_IPEX = True
except ImportError:
    import torch
    _HAS_IPEX = False

from src.trainers.sgfr_trainer import run_sgfr

OUT_DIR = ROOT / 'reports' / 'runs' / 'sgfr'
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS      = [42, 123, 456, 789, 1000]
STRATEGIES = ['random', 'kcenter', 'sgfr']


def resolve_device(requested: str) -> str:
    if requested == 'xpu':
        if _HAS_IPEX and torch.xpu.is_available():
            return 'xpu'
        print('[WARN] XPU недоступен, fallback -> CPU')
        return 'cpu'
    if requested == 'cuda':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return 'cpu'


def _mean_std(vals):
    return np.mean(vals), np.std(vals)


def main():
    parser = argparse.ArgumentParser(
        description='Ablation: random vs kcenter vs sgfr'
    )
    parser.add_argument('--budget',        type=int,   default=50)
    parser.add_argument('--replay-ratio',  type=float, default=0.3)
    parser.add_argument('--lambda-replay', type=float, default=2.0)
    parser.add_argument('--runs',          type=int,   default=3,
                        help='Прогонов на стратегию (рекомендуется 3-5)')
    parser.add_argument('--epochs',        default='10,30,20')
    parser.add_argument('--batch-size',    type=int,   default=64)
    parser.add_argument('--lr',            type=float, default=3e-4)
    parser.add_argument('--device',        default='xpu',
                        choices=['xpu', 'cuda', 'cpu'])
    args = parser.parse_args()

    epochs_per_task = [int(e) for e in args.epochs.split(',')]
    device          = resolve_device(args.device)

    print(f'\n{"="*60}')
    print(f'Ablation: random vs kcenter vs sgfr')
    print(f'budget={args.budget} | {args.runs} runs | device={device}')
    print(f'{"="*60}')

    all_results: dict = {}

    for strategy in STRATEGIES:
        print(f'\n{"─"*60}')
        print(f'Strategy: {strategy.upper()}')
        print(f'{"─"*60}')

        strategy_results = []
        for i in range(args.runs):
            seed   = SEEDS[i]
            result = run_sgfr(
                run_id=i + 1,
                seed=seed,
                strategy=strategy,
                budget=args.budget,
                epochs_per_task=epochs_per_task,
                batch_size=args.batch_size,
                lr=args.lr,
                replay_ratio=args.replay_ratio,
                lambda_replay=args.lambda_replay,
                device=device,
            )
            strategy_results.append(result)

        all_results[strategy] = strategy_results

        out_path = OUT_DIR / f'ablation_{strategy}_b{args.budget}.json'
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(strategy_results, f, indent=2, ensure_ascii=False)
        print(f'  Saved: {out_path}')

    task_names = ['PlantVillage', 'PlantDoc', 'TomatoVillage']

    header = (f"{'Метод':<10} | "
              f"{'PV':>8} | {'PD':>8} | {'TV':>8} | "
              f"{'BWT':>8} | {'Coverage':>10}")
    sep    = '-' * len(header)

    print(f'\n{"="*60}')
    print(f'Итоговое сравнение (budget={args.budget}, {args.runs} runs, mean+-std)')
    print(f'{"="*60}')
    print(header)
    print(sep)

    summary = {}
    for strategy in STRATEGIES:
        res = all_results[strategy]

        row = {}
        for tn in task_names:
            m, s = _mean_std([r['accuracy'][tn] for r in res])
            row[tn] = (m, s)
        row['bwt']      = _mean_std([r['bwt']             for r in res])
        row['coverage'] = _mean_std([r['buffer_coverage'] for r in res])
        summary[strategy] = row

        pv = f"{row['PlantVillage'][0]:.1f}+-{row['PlantVillage'][1]:.1f}"
        pd = f"{row['PlantDoc'][0]:.1f}+-{row['PlantDoc'][1]:.1f}"
        tv = f"{row['TomatoVillage'][0]:.1f}+-{row['TomatoVillage'][1]:.1f}"
        bwt = f"{row['bwt'][0]:+.1f}+-{row['bwt'][1]:.1f}"
        cov = f"{row['coverage'][0]:.1f}+-{row['coverage'][1]:.1f}%"

        print(f"{strategy:<10} | {pv:>8} | {pd:>8} | {tv:>8} | {bwt:>8} | {cov:>10}")

    print(sep)

    summary_path = OUT_DIR / f'ablation_summary_b{args.budget}.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(
            {s: {k: list(v) for k, v in row.items()}
             for s, row in summary.items()},
            f, indent=2
        )
    print(f'\n[OK] Summary saved: {summary_path}')

    if 'random' in summary and 'sgfr' in summary:
        pd_gain = (summary['sgfr']['PlantDoc'][0]
                   - summary['random']['PlantDoc'][0])
        cov_gain = (summary['sgfr']['coverage'][0]
                    - summary['random']['coverage'][0])
        print(f'\nSGFR vs Random:')
        print(f'  PlantDoc gain:      {pd_gain:+.2f}pp')
        print(f'  Coverage gain:      {cov_gain:+.1f}%')


if __name__ == '__main__':
    main()
