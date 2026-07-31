"""
Standalone inference latency benchmark: SGFR, GACL, EASE, Naive FT.

Usage:
    python scripts/analysis/benchmark_inference.py
    python scripts/analysis/benchmark_inference.py --device xpu --n-timed 100
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.models.convnext_model import TomatoConvNeXt
from src.trainers.sgfr_leafnet_trainer import DTYPE, CKPT_S1

RUNS_BASE = ROOT / 'reports' / 'runs'


# Helpers

def _sync(device: str):
    if device == 'xpu' and hasattr(torch, 'xpu'):
        torch.xpu.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()


def _bench(fn, device: str, n_warmup: int, n_timed: int) -> float:
    for _ in range(n_warmup):
        fn()
    _sync(device)
    times = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    return sum(times) / len(times)


def _load_backbone(device: str) -> TomatoConvNeXt:
    model = TomatoConvNeXt(num_classes=11, pretrained=False)
    ckpts = sorted(CKPT_S1.glob('best_*.pth')) if CKPT_S1.exists() else []
    if ckpts:
        ckpt  = torch.load(str(ckpts[-1]), map_location='cpu', weights_only=False)
        state = ckpt.get('model_state_dict', ckpt)
        ms    = model.state_dict()
        model.load_state_dict(
            {k: v for k, v in state.items() if k in ms and v.shape == ms[k].shape},
            strict=False)
    model = model.to(device)
    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=_opt, dtype=DTYPE)
        del _opt
    model.eval()
    return model


def _pick_latest_run(run_dir: Path, filename: str) -> Path | None:
    candidates = sorted(
        (run_dir / 'checkpoints').glob(f'run_*/{filename}'),
        key=lambda p: p.parent.name,
    )
    return candidates[-1] if candidates else None


def _input_dtype(device: str) -> torch.dtype:
    return DTYPE if device == 'xpu' else torch.float32


def _dummy(batch: int, device: str) -> torch.Tensor:
    return torch.zeros(batch, 3, 224, 224, dtype=_input_dtype(device), device=device)


# SGFR / Naive FT  (frozen backbone + linear head, O(1))

def bench_sgfr(device: str, n_warmup: int, n_timed: int) -> dict:
    print('[SGFR]    backbone + linear head (O(1) inference)')
    model = _load_backbone(device)
    b1, b32 = _dummy(1, device), _dummy(32, device)

    @torch.no_grad()
    def _fwd(x):
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            model(x)

    ms_b1  = _bench(lambda: _fwd(b1),  device, n_warmup, n_timed)
    ms_b32 = _bench(lambda: _fwd(b32), device, n_warmup, n_timed) / 32
    return {'ms_b1': round(ms_b1, 3), 'ms_b32': round(ms_b32, 3), 'device': device}


def bench_naiveft(device: str, n_warmup: int, n_timed: int) -> dict:
    print('[Naive FT] backbone + expanding linear head (O(1) inference, same as SGFR)')
    return bench_sgfr(device, n_warmup, n_timed)


# GACL  (backbone + W matmul, O(1))

def bench_gacl(device: str, n_warmup: int, n_timed: int) -> dict:
    print('[GACL]    backbone + W matmul (O(1) inference)')
    resume = _pick_latest_run(RUNS_BASE / 'gacl_leafnet_r1.0', 'gacl_resume.pt')
    if resume is None:
        print('  [SKIP] no checkpoint')
        return {}
    ckpt = torch.load(str(resume), map_location='cpu', weights_only=False)
    W    = ckpt['clf']['W'].float().to(device)   # [768, 88]

    model = _load_backbone(device)
    b1, b32 = _dummy(1, device), _dummy(32, device)

    @torch.no_grad()
    def _fwd(x):
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            out = model.model.convnext(pixel_values=x)
        out.pooler_output.float() @ W

    ms_b1  = _bench(lambda: _fwd(b1),  device, n_warmup, n_timed)
    ms_b32 = _bench(lambda: _fwd(b32), device, n_warmup, n_timed) / 32
    return {'ms_b1': round(ms_b1, 3), 'ms_b32': round(ms_b32, 3), 'device': device}


def bench_ease(device: str, n_warmup: int, n_timed: int) -> dict:
    from mammoth_integration.ease_convnext import TaskAdapterSet
    from src.trainers.ease_leafnet_trainer import (
        ADAPT_STAGES, register_adapter_hooks, remove_hooks,
    )

    resume = _pick_latest_run(RUNS_BASE / 'ease_leafnet_b64', 'ease_resume.pt')
    if resume is None:
        print('  [SKIP] no checkpoint')
        return {}

    ckpt       = torch.load(str(resume), map_location='cpu', weights_only=False)
    bottleneck = ckpt.get('hyperparams', {}).get('bottleneck', 64)
    n_adapters = len(ckpt['adapter_states'])
    prototypes = ckpt['prototype_states']

    print(f'[EASE]    backbone × {n_adapters} adapter passes + NCM  (O(T) inference)')

    adapter_sets = []
    for state in ckpt['adapter_states']:
        ada = TaskAdapterSet(adapt_stages=ADAPT_STAGES, bottleneck_dim=bottleneck)
        ada.load_state_dict(state)
        ada.to(device).eval()
        adapter_sets.append(ada)

    proto_data = []
    for protos in prototypes:
        if not protos:
            proto_data.append(None)
            continue
        cids = sorted(protos.keys())
        pm   = torch.stack([protos[c] for c in cids]).float().to(device)
        proto_data.append((cids, pm))

    model = _load_backbone(device)
    b1, b32 = _dummy(1, device), _dummy(32, device)

    @torch.no_grad()
    def _fwd(x):
        for adapter_set, pd in zip(adapter_sets, proto_data):
            if pd is None:
                continue
            _, pm = pd
            hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)
            try:
                with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                    out  = model.model.convnext(pixel_values=x)
                feat = F.normalize(out.pooler_output.float(), dim=1)
            finally:
                remove_hooks(hooks)
            feat @ pm.T

    ms_b1  = _bench(lambda: _fwd(b1),  device, n_warmup, n_timed)
    ms_b32 = _bench(lambda: _fwd(b32), device, n_warmup, n_timed) / 32
    return {'ms_b1': round(ms_b1, 3), 'ms_b32': round(ms_b32, 3), 'device': device}


def bench_fecam(device: str, n_warmup: int, n_timed: int) -> dict:
    N_CLASSES = 88
    FEAT_DIM  = 768

    print(f'[FeCAM]   backbone (XPU) + Mahalanobis NCM (CPU)  '
          f'[{N_CLASSES} classes, D={FEAT_DIM}]')

    model = _load_backbone(device)

    # Synthetic class statistics (same memory layout as real run)
    protos   = torch.randn(N_CLASSES, FEAT_DIM)                    # [C, D]
    cov_invs = torch.eye(FEAT_DIM).unsqueeze(0).expand(N_CLASSES, -1, -1).clone()  # [C, D, D]

    @torch.no_grad()
    def _fwd(x):
        # 1. Backbone on XPU
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            out = model.model.convnext(pixel_values=x)
        feats = out.pooler_output.float().cpu()          # [B, D] on CPU

        # 2. Mahalanobis NCM (mirrors FeCAMClassifier.predict, chunk_size=128)
        B    = feats.shape[0]
        diff = feats.unsqueeze(1) - protos.unsqueeze(0)  # [B, C, D]
        tmp  = torch.einsum('bci,cij->bcj', diff, cov_invs)  # [B, C, D]
        _    = (tmp * diff).sum(-1).argmin(dim=1)            # [B]

    ms_b1  = _bench(lambda: _fwd(_dummy(1,  device)), device, n_warmup, n_timed)
    ms_b32 = _bench(lambda: _fwd(_dummy(32, device)), device, n_warmup, n_timed) / 32
    return {'ms_b1': round(ms_b1, 3), 'ms_b32': round(ms_b32, 3), 'device': device}


# DER++  (backbone + linear head, identical pipeline to SGFR)

def bench_derpp(device: str, n_warmup: int, n_timed: int) -> dict:
    print('[DER++]   backbone + linear head (O(1) inference, same as SGFR)')
    return bench_sgfr(device, n_warmup, n_timed)


# Main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',   default='xpu')
    parser.add_argument('--n-warmup', type=int, default=20)
    parser.add_argument('--n-timed',  type=int, default=100)
    parser.add_argument('--out', type=Path, default=None,
                        help='Output path (default: reports/inference_benchmark[_cpu].json)')
    args = parser.parse_args()

    device = args.device
    if device == 'xpu' and not (hasattr(torch, 'xpu') and torch.xpu.is_available()):
        device = 'cpu'

    print(f'Device: {device}  warmup={args.n_warmup}  timed={args.n_timed}\n')

    results = {
        'SGFR':     bench_sgfr(device,     args.n_warmup, args.n_timed),
        'Naive FT': bench_naiveft(device,  args.n_warmup, args.n_timed),
        'GACL':     bench_gacl(device,     args.n_warmup, args.n_timed),
        'EASE':     bench_ease(device,     args.n_warmup, args.n_timed),
        'FeCAM':    bench_fecam(device,    args.n_warmup, args.n_timed),
        'DER++':    bench_derpp(device,    args.n_warmup, args.n_timed),
    }

    print()
    print('=' * 60)
    print(f'  {"Method":<12}  {"b1 (ms)":>10}  {"b32 ms/img":>12}  {"b1/b32":>8}')
    print('  ' + '-' * 56)
    for name, r in results.items():
        if not r:
            print(f'  {name:<12}  {"N/A":>10}')
            continue
        speedup = r['ms_b1'] / r['ms_b32']
        print(f'  {name:<12}  {r["ms_b1"]:>10.2f}  {r["ms_b32"]:>12.3f}  {speedup:>7.1f}x')
    print('=' * 60)

    sfx = '' if device == 'xpu' else f'_{device}'
    out = args.out or (ROOT / 'reports' / f'inference_benchmark{sfx}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        json.dump({'device': device, 'results': results}, f, indent=2)
    print(f'\nSaved -> {out}')


if __name__ == '__main__':
    main()
