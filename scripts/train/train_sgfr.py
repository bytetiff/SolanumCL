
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
from src.utils.energy_meter import EnergyMeter

OUT_DIR = ROOT / 'reports' / 'runs' / 'sgfr'
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 1000, 2024, 3141, 9999, 7777, 314]


def resolve_device(requested: str) -> str:
    if requested == 'xpu':
        if _HAS_IPEX and torch.xpu.is_available():
            return 'xpu'
        print('[WARN] XPU недоступен, fallback -> CPU')
        return 'cpu'
    if requested == 'cuda':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return 'cpu'


def main():
    parser = argparse.ArgumentParser(description='Train SGFR Class-IL')
    parser.add_argument('--strategy',      default='sgfr',
                        choices=['sgfr', 'kcenter', 'random'])
    parser.add_argument('--budget',        type=int,   default=50,
                        help='Признаков на класс в буфере')
    parser.add_argument('--replay-ratio',  type=float, default=0.3,
                        help='Доля replay в батче')
    parser.add_argument('--lambda-replay', type=float, default=2.0,
                        help='Вес replay loss')
    parser.add_argument('--runs',          type=int,   default=5)
    parser.add_argument('--epochs',        default='10,30,10',
                        help='Эпохи для каждой задачи (PV,PD,TV)')
    parser.add_argument('--batch-size',    type=int,   default=32)
    parser.add_argument('--lr',            type=float, default=3e-4)
    parser.add_argument('--device',        default='xpu',
                        choices=['xpu', 'cuda', 'cpu'])
    parser.add_argument('--cosine-head',      action='store_true',
                        help='Использовать косинусный классификатор вместо Linear')
    parser.add_argument('--uniform-budget',   action='store_true',
                        help='Равномерный бюджет на класс (отключает P-Size)')
    args = parser.parse_args()

    epochs_per_task = [int(e) for e in args.epochs.split(',')]
    assert len(epochs_per_task) == 3, '--epochs должен содержать 3 значения'

    device = resolve_device(args.device)

    print(f'\n{"="*60}')
    print(f'SGFR | strategy={args.strategy} | budget={args.budget} | '
          f'{args.runs} runs | device={device}')
    print(f'epochs={epochs_per_task} | replay_ratio={args.replay_ratio} | '
          f'lambda={args.lambda_replay}')
    print(f'{"="*60}')

    results = []
    for i in range(args.runs):
        seed   = SEEDS[i]
        em = EnergyMeter(interval=2.0)
        em.start()
        result = run_sgfr(
            run_id=i + 1,
            seed=seed,
            strategy=args.strategy,
            budget=args.budget,
            epochs_per_task=epochs_per_task,
            batch_size=args.batch_size,
            lr=args.lr,
            replay_ratio=args.replay_ratio,
            lambda_replay=args.lambda_replay,
            device=device,
            cosine_head=args.cosine_head,
            psize=not args.uniform_budget,
        )
        energy = em.stop()
        result['energy'] = {
            'mean_power_w': energy.mean_power_w,
            'max_power_w':  energy.max_power_w,
            'energy_j':     energy.energy_j,
            'energy_wh':    energy.energy_wh,
            'co2_g':        energy.co2_g,
            'samples':      energy.samples,
        }
        print(f'  Energy: {energy.mean_power_w:.1f}W mean  '
              f'{energy.energy_j:.0f}J  {energy.co2_g:.3f}g CO2')
        results.append(result)

    suffix   = '_cosine' if args.cosine_head else ''
    bmode    = '_uniform' if args.uniform_budget else '_psize'
    out_name = f'sgfr_{args.strategy}_b{args.budget}{suffix}{bmode}_results.json'
    out_path = OUT_DIR / out_name
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\n[OK] Results saved: {out_path}')

    task_names = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
    print(f'\n{"="*60}')
    print(f'Summary ({args.runs} runs, mean +- std):')
    print(f'{"="*60}')
    for tn in task_names:
        vals = [r['accuracy'][tn] for r in results]
        print(f'  {tn:<20}: {np.mean(vals):.2f}% +- {np.std(vals):.2f}%')
    bwts = [r['bwt'] for r in results]
    print(f'  {"BWT":<20}: {np.mean(bwts):+.2f}% +- {np.std(bwts):.2f}%')
    covs = [r['buffer_coverage'] for r in results]
    print(f'  {"Buffer Coverage":<20}: {np.mean(covs):.1f}% +- {np.std(covs):.1f}%')


if __name__ == '__main__':
    main()
