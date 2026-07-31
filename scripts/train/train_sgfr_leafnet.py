
"""Command-line launcher for SGFR on LeafNet-CIL."""

import argparse
import json
import sys
import time
from pathlib import Path

# Fix UTF-8 output on Windows
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
import numpy as np

from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_TASKS,
    make_sgfr_leafnet_protocol,
    run_sgfr_leafnet,
)
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol


def main():
    parser = argparse.ArgumentParser(
        description='SGFR CIL on LeafNet (14 tasks)',
    )
    parser.add_argument('--runs',       type=int,   default=5,
                        help='Number of independent runs (default: 5)')
    parser.add_argument('--budget',     type=int,   default=50,
                        help='Budget per class (default: 50)')
    parser.add_argument('--epochs',     type=int,   default=10,
                        help='Epochs per task (default: 10)')
    parser.add_argument('--lr',         type=float, default=3e-4,
                        help='Learning rate (default: 3e-4)')
    parser.add_argument('--batch-size', type=int,   default=64,
                        help='Batch size (default: 64)')
    parser.add_argument('--device',     type=str,   default='xpu',
                        help='Device: xpu | cuda | cpu (default: xpu)')
    parser.add_argument('--no-psize',   action='store_true',
                        help='Use a uniform class budget instead of P-Size')
    parser.add_argument('--k-star',     type=int,   default=5,
                        help='SVD rank k_star (default: 5)')
    parser.add_argument('--replay-ratio', type=float, default=0.3,
                        help='Replay batch ratio (default: 0.3)')
    parser.add_argument('--resume',          action='store_true',
                        help='Resume training from checkpoint when available')
    parser.add_argument('--cosine',          action='store_true',
                        help='Use a cosine classifier head')
    parser.add_argument('--adaptive-kstar',  action='store_true',
                        help='Use adaptive k_star from a spectral-gap rule')
    parser.add_argument('--proj-geom',       action='store_true',
                        help='Compute geometric coverage in the projected SVD space')
    parser.add_argument('--weighted-replay', action='store_true',
                        help='[C] Importance-weighted replay sampling')
    parser.add_argument('--alpha',           type=float, default=0.5,
                        help='Weight of the SVD term in the SGFR utility (default: 0.5)')
    parser.add_argument('--spectral-proj',   action='store_true',
                        help='[SP] Project class weights onto per-class SVD subspace after each task')
    parser.add_argument('--save-dir',        type=str,   default=None,
                        help='Directory for run outputs')
    parser.add_argument('--imagenet-only',   action='store_true',
                        help='Use only ImageNet backbone weights without Tomato warm-start')
    parser.add_argument('--replay-balance',  type=str,   default='task',
                        choices=['uniform', 'task'],
                        help='Replay buffer sampling mode (default: task)')
    parser.add_argument('--strategy',        type=str,   default='sgfr',
                        choices=['sgfr', 'random', 'kcenter', 'weighted_random', 'spectral_weighted'],
                        help='Buffer exemplar-selection strategy (default: sgfr)')
    parser.add_argument('--spectral-head',   action='store_true',
                        help='Use a V_k-parameterized spectral classifier head')
    parser.add_argument('--lambda-replay',   type=float, default=2.0,
                        help='Replay loss weight (default: 2.0)')
    parser.add_argument('--adaptive-epochs', action='store_true',
                        help='Adapt the number of epochs to the task size: '
                             'max(n_epochs, min(50, target_steps // steps_per_epoch))')
    parser.add_argument('--target-steps',    type=int, default=5000,
                        help='Target steps per task for --adaptive-epochs (default: 5000)')
    parser.add_argument('--replay-loss-scope', type=str, default='old',
                        choices=['task', 'old', 'seen'],
                        help='Replay loss competition scope: task | old | seen (default: old)')
    parser.add_argument('--new-loss-scope', type=str, default='task',
                        choices=['task', 'seen'],
                        help='Current-task loss competition scope: task | seen (default: task)')
    parser.add_argument('--calibrate-diagonal', action='store_true',
                        help='Measure R_cal by short replay-only classifier-head calibration after each task')
    parser.add_argument('--calibration-steps', type=int, default=200,
                        help='Replay-only head-calibration steps for --calibrate-diagonal (default: 200)')
    parser.add_argument('--calibration-lr', type=float, default=None,
                        help='Learning rate for --calibrate-diagonal (default: same as --lr)')
    args = parser.parse_args()

    device = args.device
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        print('[WARN] XPU is not available; falling back to CPU')
        device = 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        print('[WARN] CUDA is not available; falling back to CPU')
        device = 'cpu'

    psize      = not args.no_psize
    budget_mode = 'psize' if psize else 'uniform'

    sfx_parts = []
    if args.imagenet_only:                   sfx_parts.append('imgnet')
    if args.cosine:                          sfx_parts.append('cosine')
    if args.adaptive_kstar:                  sfx_parts.append('adaptK')
    if args.proj_geom:                       sfx_parts.append('projG')
    if args.weighted_replay:                 sfx_parts.append('wReplay')
    if args.spectral_proj:                   sfx_parts.append('sp')
    if args.replay_balance != 'task':        sfx_parts.append(f'bal{args.replay_balance}')
    if args.spectral_head:                   sfx_parts.append('sphead')
    if args.replay_ratio != 0.3:             sfx_parts.append(f'rr{args.replay_ratio}')
    if args.lambda_replay != 2.0:            sfx_parts.append(f'lam{args.lambda_replay}')
    if args.replay_loss_scope != 'old':      sfx_parts.append(f'rls{args.replay_loss_scope}')
    if args.new_loss_scope != 'task':        sfx_parts.append(f'nls{args.new_loss_scope}')
    if args.calibrate_diagonal:              sfx_parts.append(f'rcal{args.calibration_steps}')
    if args.adaptive_epochs:                 sfx_parts.append(f'ae{args.target_steps}')
    exp_sfx = ('_' + '_'.join(sfx_parts)) if sfx_parts else ''

    save_dir = (
        Path(args.save_dir) if args.save_dir
        else ROOT / 'reports' / 'runs' / f'sgfr_leafnet_{budget_mode}{exp_sfx}'
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    calibration_lr = args.calibration_lr if args.calibration_lr is not None else args.lr
    protocol_fields = attach_fingerprints(
        make_sgfr_leafnet_protocol(
            budget=args.budget,
            psize=psize,
            strategy=args.strategy,
            replay_balance=args.replay_balance,
            replay_loss_scope=args.replay_loss_scope,
            new_loss_scope=args.new_loss_scope,
            calibrate_diagonal=args.calibrate_diagonal,
            calibration_steps=args.calibration_steps,
            calibration_lr=calibration_lr,
            n_epochs=args.epochs,
            adaptive_epochs=args.adaptive_epochs,
            target_steps=args.target_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            k_star=args.k_star,
            replay_ratio=args.replay_ratio,
            lambda_replay=args.lambda_replay,
            device=device,
            imagenet_only=args.imagenet_only,
            cosine_head=args.cosine,
            adaptive_kstar=args.adaptive_kstar,
            proj_geom=args.proj_geom,
            weighted_replay=args.weighted_replay,
            alpha=args.alpha,
            spectral_proj=args.spectral_proj,
            spectral_head=args.spectral_head,
        )
    )

    print('=' * 70)
    print(f'SGFR LeafNet CIL: {len(LEAFNET_TASKS)} tasks')
    print(f'  device={device}  runs={args.runs}  budget={args.budget}  '
          f'epochs/task={args.epochs}  psize={psize}')
    print(f'  cosine={args.cosine}  adaptive_kstar={args.adaptive_kstar}  '
          f'proj_geom={args.proj_geom}  weighted_replay={args.weighted_replay}  '
          f'alpha={args.alpha}  spectral_proj={args.spectral_proj}  strategy={args.strategy}')
    print(f'  replay_ratio={args.replay_ratio}  lambda_replay={args.lambda_replay}  '
          f'replay_loss_scope={args.replay_loss_scope}  new_loss_scope={args.new_loss_scope}')
    if args.calibrate_diagonal:
        print(f'  calibrated diagonal: steps={args.calibration_steps}  '
              f'lr={calibration_lr}')
    print(f'  results -> {save_dir}')
    print('=' * 70)

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]

    for run_id, seed in enumerate(seeds, start=1):
        out_path = save_dir / f'run_{run_id:02d}_result.json'
        if args.resume and out_path.exists():
            print(f'\n[Skip] Run {run_id} already complete ({out_path.name})')
            with open(out_path, encoding='utf-8') as f:
                existing = json.load(f)
            require_matching_protocol(
                existing,
                protocol_fields['protocol_fingerprint'],
                context=str(out_path),
            )
            all_results.append(existing)
            continue

        print(f'\n{"="*70}')
        print(f'RUN {run_id}/{args.runs}  seed={seed}')
        print(f'{"="*70}')
        t0 = time.time()

        result = run_sgfr_leafnet(
            run_id=run_id,
            seed=seed,
            budget=args.budget,
            n_epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            psize=psize,
            k_star=args.k_star,
            save_dir=save_dir / 'checkpoints',
            resume=args.resume,
            cosine_head=args.cosine,
            adaptive_kstar=args.adaptive_kstar,
            proj_geom=args.proj_geom,
            weighted_replay=args.weighted_replay,
            alpha=args.alpha,
            spectral_proj=args.spectral_proj,
            imagenet_only=args.imagenet_only,
            replay_balance=args.replay_balance,
            strategy=args.strategy,
            replay_ratio=args.replay_ratio,
            spectral_head=args.spectral_head,
            lambda_replay=args.lambda_replay,
            adaptive_epochs=args.adaptive_epochs,
            target_steps=args.target_steps,
            replay_loss_scope=args.replay_loss_scope,
            new_loss_scope=args.new_loss_scope,
            calibrate_diagonal=args.calibrate_diagonal,
            calibration_steps=args.calibration_steps,
            calibration_lr=args.calibration_lr,
        )
        all_results.append(result)

        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'  Saved: {out_path}  ({(time.time()-t0)/60:.1f} min)')

    print(f'\n{"="*70}')
    print(f'SUMMARY: {args.runs} runs, budget={args.budget}, mode={budget_mode}')
    print(f'{"="*70}')

    avg_accs = [r['avg_acc'] for r in all_results]
    bwts     = [r['bwt']     for r in all_results]

    print(f'  Avg Acc: {np.mean(avg_accs):.2f} +/- {np.std(avg_accs, ddof=1):.2f}%')
    print(f'  BWT:     {np.mean(bwts):+.2f} +/- {np.std(bwts, ddof=1):.2f}%')

    # Per-task accuracy
    task_names = all_results[0]['task_names']
    print(f'\n  Per-task accuracy (mean +/- std, n={args.runs}):')
    for name in task_names:
        vals = [r['accuracy'].get(name, 0.0) for r in all_results]
        print(f'    {name:15s}: {np.mean(vals):.2f} +/- {np.std(vals, ddof=1):.2f}%')

    summary = {
        'method':      f'sgfr_leafnet_{budget_mode}{exp_sfx}',
        **protocol_fields,
        'runs':        args.runs,
        'budget':      args.budget,
        'epochs':      args.epochs,
        'device':      device,
        'replay_loss_scope': args.replay_loss_scope,
        'new_loss_scope': args.new_loss_scope,
        'calibrate_diagonal': args.calibrate_diagonal,
        'calibration_steps': args.calibration_steps,
        'calibration_lr': args.calibration_lr if args.calibration_lr is not None else args.lr,
        'avg_acc':     {'mean': float(np.mean(avg_accs)), 'std': float(np.std(avg_accs, ddof=1))},
        'bwt':         {'mean': float(np.mean(bwts)),     'std': float(np.std(bwts, ddof=1))},
        'per_task':    {
            name: {
                'mean': float(np.mean([r['accuracy'].get(name, 0.0) for r in all_results])),
                'std':  float(np.std([r['accuracy'].get(name, 0.0) for r in all_results], ddof=1)),
            }
            for name in task_names
        },
        'all_results': all_results,
    }

    summary_path = save_dir / f'sgfr_leafnet_{budget_mode}{exp_sfx}_results.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n  Summary saved: {summary_path}')


if __name__ == '__main__':
    main()
