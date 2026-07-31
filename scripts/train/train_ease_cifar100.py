"""Command-line launcher for EASE on Seq-CIFAR-100."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--bottleneck', type=int, default=64)
    parser.add_argument('--device', type=str, default='xpu')
    parser.add_argument('--n-tasks', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--save-dir', type=str, default=None)
    args = parser.parse_args()

    device = args.device
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        device = 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    from src.trainers.ease_cifar100_trainer import run_ease_cifar100

    save_dir = (
        Path(args.save_dir) if args.save_dir
        else ROOT / 'reports' / 'runs' / 'ease_cifar100'
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 60)
    print(f'EASE Seq-CIFAR-100  runs={args.runs}  device={device}')
    print(
        f'  epochs={args.epochs}  lr={args.lr}  '
        f'batch_size={args.batch_size}  bottleneck={args.bottleneck}'
    )
    print(f'  save -> {save_dir}')
    print('=' * 60)

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]

    for run_id, seed in enumerate(seeds, 1):
        out_path = save_dir / f'run_{run_id:02d}_result.json'
        if args.resume and out_path.exists():
            print(f'[Skip] Run {run_id}')
            with open(out_path, encoding='utf-8') as f:
                all_results.append(json.load(f))
            continue

        print(f'\n{"=" * 60}\nRUN {run_id}/{args.runs}  seed={seed}\n{"=" * 60}')
        t0 = time.time()

        try:
            result = run_ease_cifar100(
                run_id=run_id,
                seed=seed,
                n_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                bottleneck=args.bottleneck,
                device=device,
                n_tasks=args.n_tasks,
            )
        except KeyboardInterrupt:
            print(f'\nInterrupted. Resume with --resume --save-dir {save_dir}')
            sys.exit(0)

        all_results.append(result)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'  Saved: {out_path}  ({(time.time() - t0) / 60:.1f} min)')

    print(f'\n{"=" * 60}\nSUMMARY\n{"=" * 60}')
    avg_accs = [r['avg_acc'] for r in all_results]
    bwts = [r['bwt'] for r in all_results]
    fms = [r['avg_forgetting'] for r in all_results]

    if len(all_results) > 1:
        print(f'  Avg Acc: {np.mean(avg_accs):.2f} +/- {np.std(avg_accs, ddof=1):.2f}%')
        print(f'  BWT:     {np.mean(bwts):+.2f} +/- {np.std(bwts, ddof=1):.2f}%')
        print(f'  FM:      {np.mean(fms):.2f} +/- {np.std(fms, ddof=1):.2f}%')
    else:
        print(f'  Avg Acc: {avg_accs[0]:.2f}%  BWT: {bwts[0]:+.2f}%  FM: {fms[0]:.2f}%')

    summary = {
        'method': 'ease_cifar100',
        'runs': args.runs,
        'epochs': args.epochs,
        'lr': args.lr,
        'bottleneck': args.bottleneck,
        'device': device,
        'avg_acc': {
            'mean': float(np.mean(avg_accs)),
            'std': float(np.std(avg_accs, ddof=1) if len(avg_accs) > 1 else 0.0),
        },
        'bwt': {
            'mean': float(np.mean(bwts)),
            'std': float(np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0),
        },
        'fm': {
            'mean': float(np.mean(fms)),
            'std': float(np.std(fms, ddof=1) if len(fms) > 1 else 0.0),
        },
        'all_results': all_results,
    }
    summary_path = save_dir / 'ease_cifar100_results.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n  Summary -> {summary_path}')


if __name__ == '__main__':
    main()
