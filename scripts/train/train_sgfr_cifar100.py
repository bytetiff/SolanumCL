
"""Command-line launcher for SGFR on Seq-CIFAR-100."""

import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import torch
import numpy as np
from src.protocol_fingerprint import (
    attach_fingerprints,
    fingerprint_config,
    require_matching_protocol,
)
from src.utils.train_logger import TrainLogger


def _require_resume_protocol(
    existing: dict,
    expected_protocol: dict,
    *,
    context: str,
    strategy: str,
    gate_gap_threshold: float,
    post_task_head_alignment: bool,
) -> None:
    expected_fingerprint = expected_protocol['protocol_fingerprint']
    try:
        require_matching_protocol(existing, expected_fingerprint, context=context)
        return
    except ValueError:
        if (
            strategy in ('gated_boundary_spectral', 'soft_gated_boundary_spectral')
            or post_task_head_alignment
        ):
            raise

    legacy_protocol = dict(expected_protocol['protocol_config'])
    legacy_protocol.pop('post_task_head_alignment', None)
    legacy_protocol.pop('adaptive_head_alignment', None)
    legacy_protocol.pop('head_alignment_mode', None)
    legacy_protocol.pop('head_alignment_steps', None)
    legacy_protocol.pop('head_alignment_lr', None)
    legacy_protocol.pop('adaptive_head_alignment_lr', None)
    legacy_protocol.pop('head_alignment_lr_low', None)
    legacy_protocol.pop('head_alignment_lr_high', None)
    legacy_protocol.pop('head_alignment_gap_source', None)
    legacy_protocol.pop('head_alignment_gap_low', None)
    legacy_protocol.pop('head_alignment_gap_high', None)
    legacy_protocol['margin_gate_type'] = 'none'
    legacy_protocol['margin_gate_gap_threshold'] = gate_gap_threshold
    legacy_fingerprint = fingerprint_config(legacy_protocol)
    actual = existing.get('protocol_fingerprint')
    if actual == legacy_fingerprint:
        return

    require_matching_protocol(existing, expected_fingerprint, context=context)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs',          type=int,   default=5)
    parser.add_argument('--budget',        type=int,   default=50)
    parser.add_argument('--epochs',        type=int,   default=20)
    parser.add_argument('--lr',            type=float, default=3e-4)
    parser.add_argument('--batch-size',    type=int,   default=64)
    parser.add_argument('--replay-ratio',  type=float, default=0.3)
    parser.add_argument('--lambda-replay', type=float, default=2.0)
    parser.add_argument('--k-star',        type=int,   default=5)
    parser.add_argument('--strategy',      type=str,   default='spectral_weighted',
                        choices=[
                            'sgfr',
                            'spectral_weighted',
                            'random',
                            'kcenter',
                            'global_margin',
                            'spectral_margin',
                            'boundary_spectral',
                            'gated_boundary_spectral',
                            'soft_gated_boundary_spectral',
                        ])
    parser.add_argument('--margin-weight', type=float, default=0.7,
                        help='Weight for global-margin score in spectral_margin (default: 0.7)')
    parser.add_argument('--boundary-ratio', type=float, default=0.2,
                        help='Class-buffer fraction reserved for boundary_spectral examples (default: 0.2)')
    parser.add_argument('--gate-gap-threshold', type=float, default=20.0,
                        help='Masked-vs-global diagonal gap threshold for gated_boundary_spectral')
    parser.add_argument('--soft-gate-low', type=float, default=10.0,
                        help='Lower masked-vs-global gap for soft_gated_boundary_spectral')
    parser.add_argument('--soft-gate-high', type=float, default=35.0,
                        help='Upper masked-vs-global gap for soft_gated_boundary_spectral')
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
    parser.add_argument('--post-task-head-alignment', action='store_true',
                        help='Apply replay-only classifier-head alignment after each task')
    parser.add_argument('--adaptive-head-alignment', action='store_true',
                        help='Choose post-task head-alignment steps from masked-vs-global gap')
    parser.add_argument('--head-alignment-steps', type=int, default=200,
                        help='Replay-only classifier-head alignment steps, or max steps for --adaptive-head-alignment (default: 200)')
    parser.add_argument('--head-alignment-lr', type=float, default=None,
                        help='Learning rate for --post-task-head-alignment (default: calibration lr or --lr)')
    parser.add_argument('--adaptive-head-alignment-lr', action='store_true',
                        help='Adapt post-task head-alignment learning rate from the same gap gate')
    parser.add_argument('--head-alignment-lr-low', type=float, default=None,
                        help='Minimum LR for --adaptive-head-alignment-lr (default: --head-alignment-lr)')
    parser.add_argument('--head-alignment-lr-high', type=float, default=None,
                        help='Maximum LR for --adaptive-head-alignment-lr (default: --head-alignment-lr)')
    parser.add_argument('--head-alignment-gap-low', type=float, default=10.0,
                        help='Lower masked-vs-global gap for --adaptive-head-alignment')
    parser.add_argument('--head-alignment-gap-high', type=float, default=35.0,
                        help='Upper masked-vs-global gap for --adaptive-head-alignment')
    parser.add_argument('--head-alignment-gap-source', type=str, default='test',
                        choices=['test', 'train'],
                        help='Source for adaptive head-alignment gap: test diagnostics or train features')
    parser.add_argument('--device',        type=str,   default='xpu')
    parser.add_argument('--n-tasks',       type=int,   default=10)
    parser.add_argument('--backbone',      type=str,   default='convnext_tiny',
                        choices=['convnext_tiny', 'resnet18', 'resnet34', 'resnet50', 'swin_t'],
                        help='Frozen image backbone for CIFAR-100 SGFR')
    parser.add_argument('--class-order',   type=str,   default='sequential',
                        choices=['sequential', 'shuffled'],
                        help='CIFAR-100 class order used to form tasks')
    parser.add_argument('--class-order-seed', type=int, default=0,
                        help='Seed for --class-order shuffled (default: 0)')
    parser.add_argument('--resume',        action='store_true')
    parser.add_argument('--save-dir',      type=str,   default=None)
    parser.add_argument('--log-level',     type=str,   default='normal',
                        choices=['quiet', 'normal', 'verbose', 'debug'])
    args = parser.parse_args()
    if args.strategy == 'soft_gated_boundary_spectral' and args.soft_gate_high <= args.soft_gate_low:
        parser.error('--soft-gate-high must be greater than --soft-gate-low')
    if args.adaptive_head_alignment:
        args.post_task_head_alignment = True
    if args.adaptive_head_alignment_lr and not args.adaptive_head_alignment:
        parser.error('--adaptive-head-alignment-lr requires --adaptive-head-alignment')
    if args.adaptive_head_alignment and args.head_alignment_gap_high <= args.head_alignment_gap_low:
        parser.error('--head-alignment-gap-high must be greater than --head-alignment-gap-low')
    logger = TrainLogger(args.log_level)

    from src.trainers.sgfr_cifar100_trainer import make_sgfr_cifar100_protocol, run_sgfr_cifar100

    device = args.device
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        device = 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    calibration_lr = args.calibration_lr if args.calibration_lr is not None else args.lr
    head_alignment_lr = (
        args.head_alignment_lr
        if args.head_alignment_lr is not None
        else calibration_lr
    )
    head_alignment_lr_low = (
        args.head_alignment_lr_low
        if args.head_alignment_lr_low is not None
        else head_alignment_lr
    )
    head_alignment_lr_high = (
        args.head_alignment_lr_high
        if args.head_alignment_lr_high is not None
        else head_alignment_lr
    )
    if args.adaptive_head_alignment_lr:
        if head_alignment_lr_low <= 0 or head_alignment_lr_high <= 0:
            parser.error('--head-alignment-lr-low and --head-alignment-lr-high must be positive')
        if head_alignment_lr_high < head_alignment_lr_low:
            parser.error('--head-alignment-lr-high must be greater than or equal to --head-alignment-lr-low')

    sfx_parts = []
    if args.backbone != 'convnext_tiny':
        sfx_parts.append(args.backbone)
    if args.strategy != 'spectral_weighted':
        sfx_parts.append(args.strategy)
    if args.strategy in (
        'boundary_spectral',
        'gated_boundary_spectral',
        'soft_gated_boundary_spectral',
    ):
        sfx_parts.append(f'br{args.boundary_ratio:g}')
    if args.strategy == 'gated_boundary_spectral':
        sfx_parts.append(f'ggap{args.gate_gap_threshold:g}')
    if args.strategy == 'soft_gated_boundary_spectral':
        sfx_parts.append(f'sgap{args.soft_gate_low:g}-{args.soft_gate_high:g}')
    if args.replay_loss_scope != 'old':
        sfx_parts.append(f'rls{args.replay_loss_scope}')
    if args.new_loss_scope != 'task':
        sfx_parts.append(f'nls{args.new_loss_scope}')
    if args.calibrate_diagonal:
        sfx_parts.append(f'rcal{args.calibration_steps}')
    if args.post_task_head_alignment:
        if args.adaptive_head_alignment:
            sfx_parts.append(
                f'adapthalign{args.head_alignment_steps}_gap'
                f'{args.head_alignment_gap_low:g}-{args.head_alignment_gap_high:g}'
            )
            if args.adaptive_head_alignment_lr:
                sfx_parts.append(
                    f'lr{head_alignment_lr_low:g}-{head_alignment_lr_high:g}'
                )
            if args.head_alignment_gap_source != 'test':
                sfx_parts.append(f'gsrc{args.head_alignment_gap_source}')
        else:
            sfx_parts.append(f'halign{args.head_alignment_steps}')
    if args.class_order == 'shuffled':
        sfx_parts.append(f'order{args.class_order_seed}')
    exp_sfx = ('_' + '_'.join(sfx_parts)) if sfx_parts else ''

    try:
        protocol_fields = attach_fingerprints(
            make_sgfr_cifar100_protocol(
                budget=args.budget,
                n_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                replay_ratio=args.replay_ratio,
                lambda_replay=args.lambda_replay,
                k_star=args.k_star,
                strategy=args.strategy,
                device=device,
                n_tasks=args.n_tasks,
                backbone=args.backbone,
                class_order=args.class_order,
                class_order_seed=args.class_order_seed,
                replay_loss_scope=args.replay_loss_scope,
                new_loss_scope=args.new_loss_scope,
                calibrate_diagonal=args.calibrate_diagonal,
                calibration_steps=args.calibration_steps,
                calibration_lr=calibration_lr,
                post_task_head_alignment=args.post_task_head_alignment,
                adaptive_head_alignment=args.adaptive_head_alignment,
                head_alignment_steps=args.head_alignment_steps,
                head_alignment_lr=head_alignment_lr,
                adaptive_head_alignment_lr=args.adaptive_head_alignment_lr,
                head_alignment_lr_low=head_alignment_lr_low,
                head_alignment_lr_high=head_alignment_lr_high,
                head_alignment_gap_source=args.head_alignment_gap_source,
                head_alignment_gap_low=args.head_alignment_gap_low,
                head_alignment_gap_high=args.head_alignment_gap_high,
                margin_weight=args.margin_weight,
                boundary_ratio=args.boundary_ratio,
                margin_gate_gap_threshold=args.gate_gap_threshold,
                margin_gate_gap_low=args.soft_gate_low,
                margin_gate_gap_high=args.soft_gate_high,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    save_dir = Path(args.save_dir) if args.save_dir \
               else ROOT / 'reports' / 'runs' / f'sgfr_cifar100{exp_sfx}'
    save_dir.mkdir(parents=True, exist_ok=True)

    logger.section("SGFR Seq-CIFAR-100")
    logger.row("config", [
        f"runs={args.runs}",
        f"device={device}",
        f"budget={args.budget}",
        f"epochs={args.epochs}",
        f"backbone={args.backbone}",
        f"strategy={args.strategy}",
        f"margin_weight={args.margin_weight:.2f}",
        f"boundary_ratio={args.boundary_ratio:.2f}",
        f"gate_gap={args.gate_gap_threshold:.2f}",
        f"soft_gate={args.soft_gate_low:.2f}..{args.soft_gate_high:.2f}",
    ])
    logger.row("order", [
        f"class_order={args.class_order}",
        f"seed={args.class_order_seed if args.class_order == 'shuffled' else 'n/a'}",
    ])
    logger.row("loss", [
        f"replay={args.replay_loss_scope}",
        f"new={args.new_loss_scope}",
        f"rcal={args.calibration_steps if args.calibrate_diagonal else 'off'}",
        (
            f"halign=adaptive:{args.head_alignment_steps}@"
            f"{args.head_alignment_gap_low:.2f}..{args.head_alignment_gap_high:.2f}"
            f",lr={head_alignment_lr_low:g}..{head_alignment_lr_high:g}"
            f",source={args.head_alignment_gap_source}"
            if args.adaptive_head_alignment and args.adaptive_head_alignment_lr
            else f"halign=adaptive:{args.head_alignment_steps}@"
            f"{args.head_alignment_gap_low:.2f}..{args.head_alignment_gap_high:.2f}"
            f",source={args.head_alignment_gap_source}"
            if args.adaptive_head_alignment
            else f"halign={args.head_alignment_steps if args.post_task_head_alignment else 'off'}"
        ),
    ])
    logger.row("save", [save_dir])

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]

    for run_id, seed in enumerate(seeds, 1):
        out_path = save_dir / f'run_{run_id:02d}_result.json'
        if args.resume and out_path.exists():
            logger.skip(run_id, out_path)
            with open(out_path, encoding='utf-8') as f:
                existing = json.load(f)
            _require_resume_protocol(
                existing,
                protocol_fields,
                context=str(out_path),
                strategy=args.strategy,
                gate_gap_threshold=args.gate_gap_threshold,
                post_task_head_alignment=args.post_task_head_alignment,
            )
            all_results.append(existing)
            continue

        logger.run_start(
            run_id,
            args.runs,
            seed,
            {
                "cifar100": "sgfr",
                "backbone": args.backbone,
                "budget": args.budget,
                "replay": args.replay_loss_scope,
                "new": args.new_loss_scope,
                "rcal": args.calibration_steps if args.calibrate_diagonal else "off",
            },
        )
        t0 = time.time()

        try:
            result = run_sgfr_cifar100(
                run_id=run_id, seed=seed,
                budget=args.budget, n_epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr,
                replay_ratio=args.replay_ratio,
                lambda_replay=args.lambda_replay,
                k_star=args.k_star, strategy=args.strategy,
                replay_loss_scope=args.replay_loss_scope,
                new_loss_scope=args.new_loss_scope,
                calibrate_diagonal=args.calibrate_diagonal,
                calibration_steps=args.calibration_steps,
                calibration_lr=args.calibration_lr,
                post_task_head_alignment=args.post_task_head_alignment,
                adaptive_head_alignment=args.adaptive_head_alignment,
                head_alignment_steps=args.head_alignment_steps,
                head_alignment_lr=args.head_alignment_lr,
                adaptive_head_alignment_lr=args.adaptive_head_alignment_lr,
                head_alignment_lr_low=args.head_alignment_lr_low,
                head_alignment_lr_high=args.head_alignment_lr_high,
                head_alignment_gap_source=args.head_alignment_gap_source,
                head_alignment_gap_low=args.head_alignment_gap_low,
                head_alignment_gap_high=args.head_alignment_gap_high,
                margin_weight=args.margin_weight,
                boundary_ratio=args.boundary_ratio,
                margin_gate_gap_threshold=args.gate_gap_threshold,
                margin_gate_gap_low=args.soft_gate_low,
                margin_gate_gap_high=args.soft_gate_high,
                device=device, n_tasks=args.n_tasks,
                backbone=args.backbone,
                class_order=args.class_order,
                class_order_seed=args.class_order_seed,
                logger=logger,
            )
        except KeyboardInterrupt:
            logger.section("Interrupted")
            logger.row("resume", [f"--resume --save-dir {save_dir}"])
            sys.exit(0)

        all_results.append(result)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.row("saved", [out_path, TrainLogger.format_duration(time.time() - t0)])

    avg_accs = [r['avg_acc'] for r in all_results]
    bwts     = [r['bwt']     for r in all_results]
    fms      = [r['avg_forgetting'] for r in all_results]

    if len(all_results) > 1:
        display_metrics = {
            'avg_acc': f'{np.mean(avg_accs):.2f} +/- {np.std(avg_accs, ddof=1):.2f}%',
            'bwt': f'{np.mean(bwts):+.2f} +/- {np.std(bwts, ddof=1):.2f}%',
            'fm': f'{np.mean(fms):.2f} +/- {np.std(fms, ddof=1):.2f}%',
        }
    else:
        display_metrics = {
            'avg_acc': f'{avg_accs[0]:.2f}%',
            'bwt': f'{bwts[0]:+.2f}%',
            'fm': f'{fms[0]:.2f}%',
        }

    summary = {
        'method': f'sgfr_cifar100{exp_sfx}', 'runs': args.runs,
        **protocol_fields,
        'budget': args.budget, 'strategy': args.strategy,
        'backbone': args.backbone,
        'class_order': args.class_order,
        'class_order_seed': args.class_order_seed if args.class_order == 'shuffled' else None,
        'margin_weight': args.margin_weight,
        'boundary_ratio': args.boundary_ratio,
        'margin_score_scope': 'seen',
        'margin_score_type': (
            'abs_boundary_rank'
            if args.strategy in (
                'boundary_spectral',
                'gated_boundary_spectral',
                'soft_gated_boundary_spectral',
            )
            else 'low_margin_rank'
        ),
        'replay_loss_scope': args.replay_loss_scope,
        'new_loss_scope': args.new_loss_scope,
        'calibrate_diagonal': args.calibrate_diagonal,
        'calibration_steps': args.calibration_steps,
        'calibration_lr': args.calibration_lr if args.calibration_lr is not None else args.lr,
        'post_task_head_alignment': args.post_task_head_alignment,
        'adaptive_head_alignment': args.adaptive_head_alignment,
        'head_alignment_mode': (
            'adaptive_gap_lr'
            if args.adaptive_head_alignment and args.adaptive_head_alignment_lr
            else 'adaptive_gap'
            if args.adaptive_head_alignment
            else ('fixed' if args.post_task_head_alignment else 'none')
        ),
        'head_alignment_steps': args.head_alignment_steps,
        'head_alignment_lr': head_alignment_lr,
        'adaptive_head_alignment_lr': args.adaptive_head_alignment_lr,
        'head_alignment_lr_low': head_alignment_lr_low,
        'head_alignment_lr_high': head_alignment_lr_high,
        'head_alignment_gap_source': args.head_alignment_gap_source,
        'head_alignment_gap_low': args.head_alignment_gap_low,
        'head_alignment_gap_high': args.head_alignment_gap_high,
        'avg_acc': {'mean': float(np.mean(avg_accs)),
                    'std':  float(np.std(avg_accs, ddof=1) if len(avg_accs) > 1 else 0)},
        'bwt':     {'mean': float(np.mean(bwts)),
                    'std':  float(np.std(bwts, ddof=1) if len(bwts) > 1 else 0)},
        'fm':      {'mean': float(np.mean(fms)),
                    'std':  float(np.std(fms, ddof=1) if len(fms) > 1 else 0)},
        'all_results': all_results,
    }
    if args.strategy == 'gated_boundary_spectral':
        summary['margin_gate_type'] = 'masked_global_gap'
        summary['margin_gate_gap_threshold'] = args.gate_gap_threshold
    elif args.strategy == 'soft_gated_boundary_spectral':
        summary['margin_gate_type'] = 'soft_masked_global_gap'
        summary['margin_gate_gap_low'] = args.soft_gate_low
        summary['margin_gate_gap_high'] = args.soft_gate_high
    summary_path = save_dir / f'sgfr_cifar100{exp_sfx}_results.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.summary(display_metrics, saved_path=summary_path)


if __name__ == '__main__':
    main()
