"""Command-line launcher for CODA-Prompt on LeafNet-CIL."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

from src.trainers.codap_leafnet_trainer import run_codap_leafnet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', type=str, default='xpu')
    parser.add_argument('--model-name', type=str, default='google/vit-base-patch16-224-in21k')
    parser.add_argument('--backbone-source', choices=['hf', 'timm'], default='hf')
    parser.add_argument(
        '--author-backbone',
        action='store_true',
        help='Use a CODA-Prompt author-style timm vit_base_patch16_224 backbone.',
    )
    parser.add_argument('--no-pretrained', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--allow-random-fallback', action='store_true')
    parser.add_argument('--pool-size', type=int, default=140)
    parser.add_argument('--prompt-length', type=int, default=8)
    parser.add_argument('--ortho-mu', type=float, default=0.0)
    parser.add_argument('--hidden-size', type=int, default=768)
    parser.add_argument('--num-hidden-layers', type=int, default=12)
    parser.add_argument('--num-attention-heads', type=int, default=12)
    parser.add_argument('--intermediate-size', type=int, default=3072)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--save-dir', type=str, default=None)
    args = parser.parse_args()
    if args.author_backbone:
        args.backbone_source = 'timm'
        if args.model_name == 'google/vit-base-patch16-224-in21k':
            args.model_name = 'vit_base_patch16_224'

    device = args.device
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        device = 'cpu'
    elif device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    save_dir = Path(args.save_dir) if args.save_dir else ROOT / 'reports' / 'runs' / 'codap_leafnet'
    save_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 60)
    print(f'CODA-Prompt LeafNet-CIL  runs={args.runs}  device={device}')
    print(f'  model={args.model_name}  source={args.backbone_source}  pretrained={not args.no_pretrained}')
    print(f'  pool={args.pool_size}  prompt_len={args.prompt_length}  epochs={args.epochs}')
    print(f'  save -> {save_dir}')
    print('=' * 60)

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]

    for run_id, seed in enumerate(seeds, 1):
        out_path = save_dir / f'run_{run_id:02d}_result.json'
        if args.resume and out_path.exists():
            print(f'[Skip] Run {run_id}')
            with open(out_path, 'r', encoding='utf-8') as f:
                all_results.append(json.load(f))
            continue

        print(f'\n{"=" * 60}\nRUN {run_id}/{args.runs}  seed={seed}\n{"=" * 60}')
        t0 = time.time()
        try:
            result = run_codap_leafnet(
                run_id=run_id,
                seed=seed,
                n_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                device=device,
                model_name=args.model_name,
                backbone_source=args.backbone_source,
                pretrained=not args.no_pretrained,
                local_files_only=args.local_files_only,
                allow_random_fallback=args.allow_random_fallback,
                pool_size=args.pool_size,
                prompt_length=args.prompt_length,
                ortho_mu=args.ortho_mu,
                hidden_size=args.hidden_size,
                num_hidden_layers=args.num_hidden_layers,
                num_attention_heads=args.num_attention_heads,
                intermediate_size=args.intermediate_size,
            )
        except KeyboardInterrupt:
            print(f'\nInterrupted. Resume with --resume --save-dir {save_dir}')
            sys.exit(0)

        all_results.append(result)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f'  Saved: {out_path}  ({(time.time() - t0) / 60:.1f} min)')

    avg_accs = [r['avg_acc'] for r in all_results]
    bwts = [r['bwt'] for r in all_results]
    fms = [r['avg_forgetting'] for r in all_results]

    print(f'\n{"=" * 60}\nSUMMARY\n{"=" * 60}')
    if len(all_results) > 1:
        print(f'  Avg Acc: {np.mean(avg_accs):.2f} +/- {np.std(avg_accs, ddof=1):.2f}%')
        print(f'  BWT:     {np.mean(bwts):+.2f} +/- {np.std(bwts, ddof=1):.2f}%')
        print(f'  FM:      {np.mean(fms):.2f} +/- {np.std(fms, ddof=1):.2f}%')
    else:
        print(f'  Avg Acc: {avg_accs[0]:.2f}%  BWT: {bwts[0]:+.2f}%  FM: {fms[0]:.2f}%')

    summary = {
        'method': 'codap_leafnet',
        'runs': args.runs,
        'model_name': args.model_name,
        'backbone_source': args.backbone_source,
        'pretrained': not args.no_pretrained,
        'pool_size': args.pool_size,
        'prompt_length': args.prompt_length,
        'avg_acc': {
            'mean': float(np.mean(avg_accs)),
            'std': float(np.std(avg_accs, ddof=1) if len(avg_accs) > 1 else 0),
        },
        'bwt': {
            'mean': float(np.mean(bwts)),
            'std': float(np.std(bwts, ddof=1) if len(bwts) > 1 else 0),
        },
        'fm': {
            'mean': float(np.mean(fms)),
            'std': float(np.std(fms, ddof=1) if len(fms) > 1 else 0),
        },
        'all_results': all_results,
    }
    summary_path = save_dir / 'codap_leafnet_results.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\n  Summary -> {summary_path}')


if __name__ == '__main__':
    main()
