
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
import numpy as np

from src.trainers.gacl_leafnet_trainer import run_gacl_leafnet, LEAFNET_TASKS


def main():
    parser = argparse.ArgumentParser(
        description='GACL CIL на LeafNet (14 задач)',
    )
    parser.add_argument('--runs',       type=int,   default=10,
                        help='Число запусков (default: 10)')
    parser.add_argument('--ridge',      type=float, default=1.0,
                        help='Ridge λ для аналитического классификатора (default: 1.0)')
    parser.add_argument('--batch-size', type=int,   default=64,
                        help='Batch size для извлечения признаков (default: 64)')
    parser.add_argument('--device',     type=str,   default='xpu',
                        help='Device: xpu | cuda | cpu (default: xpu)')
    parser.add_argument('--resume',     action='store_true',
                        help='Возобновить обучение из checkpoint (если есть)')
    parser.add_argument('--save-dir',      type=str,   default=None,
                        help='Директория для сохранения результатов')
    parser.add_argument('--imagenet-only', action='store_true',
                        help='ImageNet backbone без Stage-1 Tomato warmstart')
    args = parser.parse_args()

    device = args.device
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        print('[WARN] XPU недоступен, переключаемся на CPU')
        device = 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print('[WARN] CUDA недоступна, переключаемся на CPU')
        device = 'cpu'

    sfx = '_imgnet' if args.imagenet_only else ''
    save_dir = (
        Path(args.save_dir) if args.save_dir
        else ROOT / 'reports' / 'runs' / f'gacl_leafnet_r{args.ridge}{sfx}'
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print(f'GACL LeafNet CIL: {len(LEAFNET_TASKS) + 1} задач (Tomato + {len(LEAFNET_TASKS)} CIL)')
    print(f'  device={device}  runs={args.runs}  ridge={args.ridge}  '
          f'batch_size={args.batch_size}')
    print(f'  results → {save_dir}')
    print('=' * 70)

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]

    for run_id, seed in enumerate(seeds, start=1):
        out_path = save_dir / f'run_{run_id:02d}_result.json'
        if args.resume and out_path.exists():
            print(f'\n[Skip] Run {run_id} already complete ({out_path.name})')
            with open(out_path) as f:
                all_results.append(json.load(f))
            continue

        print(f'\n{"="*70}')
        print(f'RUN {run_id}/{args.runs}  seed={seed}')
        print(f'{"="*70}')
        t0 = time.time()

        try:
            result = run_gacl_leafnet(
                run_id=run_id,
                seed=seed,
                batch_size=args.batch_size,
                device=device,
                ridge=args.ridge,
                save_dir=save_dir / 'checkpoints',
                resume=args.resume,
                imagenet_only=args.imagenet_only,
            )
        except KeyboardInterrupt:
            print(f'\nTraining interrupted at run {run_id}.')
            print(f'Resume with: python scripts/train/train_gacl_leafnet.py '
                  f'--runs {args.runs} --ridge {args.ridge} '
                  f'--save-dir {save_dir} --resume')
            sys.exit(0)

        all_results.append(result)

        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'  Saved: {out_path}  ({(time.time()-t0)/60:.1f} min)')

    print(f'\n{"="*70}')
    print(f'SUMMARY: {args.runs} runs, ridge={args.ridge}')
    print(f'{"="*70}')

    avg_accs = [r['avg_acc'] for r in all_results]
    bwts     = [r['bwt']     for r in all_results]

    if len(all_results) > 1:
        print(f'  Avg Acc: {np.mean(avg_accs):.2f} ± {np.std(avg_accs, ddof=1):.2f}%')
        print(f'  BWT:     {np.mean(bwts):+.2f} ± {np.std(bwts, ddof=1):.2f}%')
    else:
        print(f'  Avg Acc: {avg_accs[0]:.2f}%')
        print(f'  BWT:     {bwts[0]:+.2f}%')

    task_names = all_results[0]['task_names']
    print(f'\n  Per-task accuracy (n={args.runs}):')
    for name in task_names:
        vals = [r['accuracy'].get(name, 0.0) for r in all_results]
        if len(vals) > 1:
            print(f'    {name:20s}: {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}%')
        else:
            print(f'    {name:20s}: {vals[0]:.2f}%')

    summary = {
        'method':     f'gacl_leafnet_r{args.ridge}',
        'runs':       args.runs,
        'ridge':      args.ridge,
        'device':     device,
        'avg_acc': {
            'mean': float(np.mean(avg_accs)),
            'std':  float(np.std(avg_accs, ddof=1) if len(avg_accs) > 1 else 0.0),
        },
        'bwt': {
            'mean': float(np.mean(bwts)),
            'std':  float(np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0),
        },
        'per_task': {
            name: {
                'mean': float(np.mean([r['accuracy'].get(name, 0.0) for r in all_results])),
                'std':  float(np.std([r['accuracy'].get(name, 0.0) for r in all_results],
                              ddof=1) if len(all_results) > 1 else 0.0),
            }
            for name in task_names
        },
        'all_results': all_results,
    }

    summary_path = save_dir / f'gacl_leafnet_r{args.ridge}_results.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n  Summary saved: {summary_path}')


if __name__ == '__main__':
    main()
