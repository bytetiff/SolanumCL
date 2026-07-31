
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
import numpy as np

from src.trainers.joint_leafnet_trainer import run_joint_leafnet, LEAFNET_TASKS


def main():
    parser = argparse.ArgumentParser(
        description='Joint Training на LeafNet (верхняя граница)',
    )
    parser.add_argument('--runs',             type=int,   default=10,
                        help='Число запусков (default: 10)')
    parser.add_argument('--epochs',           type=int,   default=30,
                        help='Эпох обучения (default: 30)')
    parser.add_argument('--lr',               type=float, default=3e-4,
                        help='Learning rate (default: 3e-4)')
    parser.add_argument('--batch-size',       type=int,   default=64,
                        help='Batch size (default: 64)')
    parser.add_argument('--device',           type=str,   default='xpu',
                        help='Device: xpu | cuda | cpu (default: xpu)')
    parser.add_argument('--freeze-backbone',  action='store_true',
                        help='Заморозить backbone (только классификатор обучается)')
    parser.add_argument('--resume',           action='store_true',
                        help='Возобновить обучение из checkpoint (если есть)')
    parser.add_argument('--save-dir',         type=str,   default=None,
                        help='Директория для сохранения результатов')
    args = parser.parse_args()

    device = args.device
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        print('[WARN] XPU недоступен, переключаемся на CPU')
        device = 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print('[WARN] CUDA недоступна, переключаемся на CPU')
        device = 'cpu'

    mode_sfx = '_frozen' if args.freeze_backbone else '_finetune'
    save_dir = (
        Path(args.save_dir) if args.save_dir
        else ROOT / 'reports' / 'runs' / f'joint_leafnet{mode_sfx}'
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print(f'Joint Training LeafNet: 88 классов, {"frozen backbone" if args.freeze_backbone else "full fine-tune"}')
    print(f'  device={device}  runs={args.runs}  epochs={args.epochs}  lr={args.lr}')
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
            result = run_joint_leafnet(
                run_id=run_id,
                seed=seed,
                n_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
                freeze_backbone=args.freeze_backbone,
                save_dir=save_dir / 'checkpoints',
                resume=args.resume,
            )
        except KeyboardInterrupt:
            print(f'\nTraining interrupted at run {run_id}.')
            print(f'Resume with: python scripts/train/train_joint_leafnet.py '
                  f'--runs {args.runs} --epochs {args.epochs} '
                  f'{"--freeze-backbone " if args.freeze_backbone else ""}'
                  f'--save-dir {save_dir} --resume')
            sys.exit(0)

        all_results.append(result)

        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'  Saved: {out_path}  ({(time.time()-t0)/60:.1f} min)')

    print(f'\n{"="*70}')
    print(f'SUMMARY: {args.runs} runs, {"frozen backbone" if args.freeze_backbone else "full fine-tune"}, {args.epochs} epochs')
    print(f'{"="*70}')

    avg_accs     = [r['avg_acc']     for r in all_results]
    overall_accs = [r['overall_acc'] for r in all_results]

    if len(all_results) > 1:
        print(f'  Avg Task Acc: {np.mean(avg_accs):.2f} ± {np.std(avg_accs, ddof=1):.2f}%')
        print(f'  Overall Acc:  {np.mean(overall_accs):.2f} ± {np.std(overall_accs, ddof=1):.2f}%')
        print(f'  BWT:          0.00% (by definition)')
    else:
        print(f'  Avg Task Acc: {avg_accs[0]:.2f}%')
        print(f'  Overall Acc:  {overall_accs[0]:.2f}%')
        print(f'  BWT:          0.00% (by definition)')

    task_names = ['Tomato'] + [t for t, _ in LEAFNET_TASKS]
    print(f'\n  Per-task accuracy (n={args.runs}):')
    for name in task_names:
        vals = [r['accuracy'].get(name, 0.0) for r in all_results]
        if len(vals) > 1:
            print(f'    {name:20s}: {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}%')
        else:
            print(f'    {name:20s}: {vals[0]:.2f}%')

    mode_name = f'joint_leafnet{mode_sfx}'
    summary = {
        'method':   mode_name,
        'runs':     args.runs,
        'epochs':   args.epochs,
        'device':   device,
        'freeze_backbone': args.freeze_backbone,
        'avg_acc': {
            'mean': float(np.mean(avg_accs)),
            'std':  float(np.std(avg_accs, ddof=1) if len(avg_accs) > 1 else 0.0),
        },
        'overall_acc': {
            'mean': float(np.mean(overall_accs)),
            'std':  float(np.std(overall_accs, ddof=1) if len(overall_accs) > 1 else 0.0),
        },
        'bwt': {'mean': 0.0, 'std': 0.0},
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

    summary_path = save_dir / f'{mode_name}_results.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n  Summary saved: {summary_path}')


if __name__ == '__main__':
    main()
