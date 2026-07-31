
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


try:
    import intel_extension_for_pytorch as ipex
    ipex.optimize(torch.nn.Linear(2, 2).eval(), dtype=torch.float16)
    _HAS_IPEX = True
except Exception:
    ipex      = None
    _HAS_IPEX = False

try:
    from torchinfo import summary as _torchinfo_summary
    _HAS_TORCHINFO = True
except Exception:
    _HAS_TORCHINFO = False

from src.models.convnext_model import TomatoConvNeXt, expand_classifier_head
from mammoth_integration.ease_convnext import (
    TaskAdapterSet, register_adapter_hooks, remove_hooks as remove_ease_hooks,
)
from mammoth_integration.inflora_convnext import (
    TaskLoRASet, register_lora_hooks, remove_hooks as remove_lora_hooks,
)


CKPT_S1   = ROOT / 'checkpoints' / 'stage1' / 'stage1_plantvillage_best.pth'
CKPT_BUF  = ROOT / 'checkpoints' / 'cil' / 'sgfr_v2'  / 'run_01' / 'buffer_final.pt'

IMG_SIZE     = 224
FEAT_DIM     = 768
N_CLASSES    = 15
N_TASKS      = 3
ADAPT_STAGES = (2, 3)
BUFFER_VECS  = 735

N_WARMUP = 50
N_TIMED  = 200
BATCH_1  = 1
BATCH_32 = 32

E2E_DATASET = ROOT / 'src' / 'data' / 'raw' / 'plantvillage'
E2E_WARMUP  = 10
E2E_TIMED   = 100
E2E_BATCH   = 32


def get_device() -> str:
    if torch.xpu.is_available():  return 'xpu'
    if torch.cuda.is_available(): return 'cuda'
    return 'cpu'


def get_dtype(device: str) -> torch.dtype:
    if device == 'xpu' and not _HAS_IPEX:
        return torch.bfloat16
    if device == 'cpu':
        return torch.float32
    return torch.float16


def prepare(model: nn.Module, device: str, dtype: torch.dtype) -> nn.Module:
    model = model.to(device)
    if _HAS_IPEX and device == 'xpu':
        return ipex.optimize(model, dtype=dtype)
    return model.to(dtype)


def sync(device: str):
    if device == 'xpu':   torch.xpu.synchronize()
    elif device == 'cuda': torch.cuda.synchronize()


def reset_peak(device: str):
    if device == 'xpu':    torch.xpu.reset_peak_memory_stats(); torch.xpu.empty_cache()
    elif device == 'cuda': torch.cuda.reset_peak_memory_stats(); torch.cuda.empty_cache()


def peak_mb(device: str) -> float:
    if device == 'xpu':    return torch.xpu.max_memory_allocated()  / 1024**2
    if device == 'cuda':   return torch.cuda.max_memory_allocated()  / 1024**2
    return 0.0


def count_params(model: nn.Module) -> Tuple[int, int]:
    total  = sum(p.numel() for p in model.parameters())
    grad   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, grad


def gmacs(model: nn.Module) -> float:
    if not _HAS_TORCHINFO:
        return float('nan')
    try:
        info = _torchinfo_summary(
            model, input_size=(1, 3, IMG_SIZE, IMG_SIZE),
            verbose=0, col_names=["num_params"],
        )
        return info.total_mult_adds / 1e9
    except Exception:
        return float('nan')


def timeit(fn: Callable, dummy_fn: Callable,
           n_warmup: int, n_timed: int,
           device: str) -> Tuple[float, float]:
    for _ in range(n_warmup):
        fn(dummy_fn()); sync(device)

    times = []
    for _ in range(n_timed):
        x = dummy_fn()
        sync(device)
        t0 = time.perf_counter()
        fn(x)
        sync(device)
        times.append((time.perf_counter() - t0) * 1000)

    arr = np.array(times)
    return float(arr.mean()), float(arr.std())


def dummy(batch: int, device: str) -> Callable:
    return lambda: torch.randn(batch, 3, IMG_SIZE, IMG_SIZE, device=device)


def load_backbone(n_extra_classes: int = 5) -> TomatoConvNeXt:
    model = TomatoConvNeXt(num_classes=10, pretrained=False)
    if CKPT_S1.exists():
        ckpt     = torch.load(str(CKPT_S1), map_location='cpu')
        state    = ckpt.get('model_state_dict', ckpt)
        mstate   = model.state_dict()
        filtered = {k: v for k, v in state.items()
                    if k in mstate and v.shape == mstate[k].shape}
        model.load_state_dict(filtered, strict=False)
        print(f'  backbone: {len(filtered)} tensors loaded')
    expand_classifier_head(model, n_extra_classes)
    return model


def profile_naive_ft(device: str, dtype: torch.dtype, n_runs: int) -> dict:
    print('\n[Naive FT]')
    model = load_backbone()
    n_total, n_cil = count_params(model)
    g = gmacs(model)
    model = prepare(model.eval(), device, dtype)

    ac = torch.amp.autocast(device_type=device, enabled=(device != 'cpu'), dtype=dtype)

    @torch.no_grad()
    def fwd(x):
        with ac: return model(x)

    reset_peak(device)
    fwd(torch.randn(BATCH_32, 3, IMG_SIZE, IMG_SIZE, device=device)); sync(device)
    peak = peak_mb(device)

    means_1, means_32 = [], []
    for _ in range(n_runs):
        m1,  _ = timeit(fwd, dummy(BATCH_1,  device), N_WARMUP, N_TIMED, device)
        m32, _ = timeit(fwd, dummy(BATCH_32, device), N_WARMUP, N_TIMED, device)
        means_1.append(m1); means_32.append(m32)

    ms1  = (np.mean(means_1),  np.std(means_1))
    ms32 = (np.mean(means_32), np.std(means_32))
    print(f'  ms/b1={ms1[0]:.2f}±{ms1[1]:.2f}  '
          f'ms/b32={ms32[0]:.2f}±{ms32[1]:.2f}  peak={peak:.0f}MB')
    print(f'  total={n_total:,}  cil_updated={n_cil:,} (all)  GMACs={g:.2f}')

    return dict(method='Naive FT',
                ms_b1=ms1[0], std_b1=ms1[1],
                ms_b32=ms32[0], std_b32=ms32[1],
                peak_mb=peak, n_total=n_total, n_cil=n_cil,
                gmacs=g, adapter_mb=0.0, buffer_mb=0.0,
                fwd=fwd)


def profile_sgfr(device: str, dtype: torch.dtype, n_runs: int) -> dict:
    print('\n[SGFR v2]')
    model = load_backbone()
    for name, p in model.named_parameters():
        p.requires_grad = ('classifier' in name)
    n_total, n_cil = count_params(model)
    g = gmacs(model)

    if CKPT_BUF.exists():
        buf    = torch.load(str(CKPT_BUF), map_location='cpu')
        protos = F.normalize(
            torch.stack([v['features'].float().mean(0) for v in buf.values()]), dim=1
        ).to(device)
        print(f'  prototypes: {protos.shape[0]} classes from buffer')
    else:
        protos = F.normalize(torch.randn(N_CLASSES, FEAT_DIM), dim=1).to(device)
        print('  WARNING: buffer not found — random prototypes')
    buf_mb = BUFFER_VECS * FEAT_DIM * 4 / 1024**2

    model = prepare(model.eval(), device, dtype)
    ac    = torch.amp.autocast(device_type=device, enabled=(device != 'cpu'), dtype=dtype)

    cache: List[torch.Tensor] = []
    def _hook(m, inp, out):
        cache.clear(); cache.append(inp[0].detach().float())
    model.model.classifier.register_forward_hook(_hook)

    @torch.no_grad()
    def fwd(x):
        cache.clear()
        with ac: model(x)
        return torch.cdist(F.normalize(cache[0], dim=1), protos).argmin(dim=1)

    reset_peak(device)
    fwd(torch.randn(BATCH_32, 3, IMG_SIZE, IMG_SIZE, device=device)); sync(device)
    peak = peak_mb(device)

    f_rand = F.normalize(torch.randn(BATCH_32, FEAT_DIM, device=device), dim=1)
    ncm_t  = []
    for _ in range(N_TIMED):
        sync(device); t0 = time.perf_counter()
        torch.cdist(f_rand, protos).argmin(dim=1)
        sync(device); ncm_t.append((time.perf_counter() - t0) * 1000)
    ms_ncm = float(np.mean(ncm_t))

    means_1, means_32 = [], []
    for _ in range(n_runs):
        m1,  _ = timeit(fwd, dummy(BATCH_1,  device), N_WARMUP, N_TIMED, device)
        m32, _ = timeit(fwd, dummy(BATCH_32, device), N_WARMUP, N_TIMED, device)
        means_1.append(m1); means_32.append(m32)

    ms1  = (np.mean(means_1),  np.std(means_1))
    ms32 = (np.mean(means_32), np.std(means_32))
    print(f'  ms/b1={ms1[0]:.2f}±{ms1[1]:.2f}  '
          f'ms/b32={ms32[0]:.2f}±{ms32[1]:.2f}  peak={peak:.0f}MB')
    head_mb = n_cil * 4 / 1024**2
    print(f'  total={n_total:,}  cil_updated={n_cil:,} (head only, {head_mb:.3f}MB)  '
          f'GMACs={g:.2f}  buffer={buf_mb:.2f}MB')
    print(f'  NCM overhead: {ms_ncm:.3f} ms/b32 = {ms_ncm/ms32[0]*100:.1f}%')

    return dict(method='SGFR v2',
                ms_b1=ms1[0], std_b1=ms1[1],
                ms_b32=ms32[0], std_b32=ms32[1],
                peak_mb=peak, n_total=n_total, n_cil=n_cil,
                gmacs=g, adapter_mb=0.0, buffer_mb=buf_mb,
                ms_ncm=ms_ncm, fwd=fwd)


def profile_ewc(device: str, dtype: torch.dtype, n_runs: int) -> dict:
    print('\n[EWC]')
    model = load_backbone()
    n_total, n_cil = count_params(model)
    g = gmacs(model)
    model = prepare(model.eval(), device, dtype)

    ac = torch.amp.autocast(device_type=device, enabled=(device != 'cpu'), dtype=dtype)

    @torch.no_grad()
    def fwd(x):
        with ac: return model(x)

    reset_peak(device)
    fwd(torch.randn(BATCH_32, 3, IMG_SIZE, IMG_SIZE, device=device)); sync(device)
    peak = peak_mb(device)

    means_1, means_32 = [], []
    for _ in range(n_runs):
        m1,  _ = timeit(fwd, dummy(BATCH_1,  device), N_WARMUP, N_TIMED, device)
        m32, _ = timeit(fwd, dummy(BATCH_32, device), N_WARMUP, N_TIMED, device)
        means_1.append(m1); means_32.append(m32)

    ms1  = (np.mean(means_1),  np.std(means_1))
    ms32 = (np.mean(means_32), np.std(means_32))
    print(f'  ms/b1={ms1[0]:.2f}±{ms1[1]:.2f}  '
          f'ms/b32={ms32[0]:.2f}±{ms32[1]:.2f}  peak={peak:.0f}MB')
    print(f'  total={n_total:,}  cil_updated={n_cil:,} (all)  GMACs={g:.2f}')

    return dict(method='EWC',
                ms_b1=ms1[0], std_b1=ms1[1],
                ms_b32=ms32[0], std_b32=ms32[1],
                peak_mb=peak, n_total=n_total, n_cil=n_cil,
                gmacs=g, adapter_mb=0.0, buffer_mb=0.0,
                fwd=fwd)


def profile_inflora(device: str, dtype: torch.dtype, n_runs: int) -> dict:
    print('\n[InfLoRA]')
    model = load_backbone()
    n_total, _ = count_params(model)
    g = gmacs(model)
    model = prepare(model.eval(), device, dtype)

    lora_sets = [
        prepare(TaskLoRASet(adapt_stages=ADAPT_STAGES, rank=8).eval(), device, dtype)
        for _ in range(N_TASKS)
    ]
    n_lora   = sum(ls.n_params() for ls in lora_sets)
    n_cil    = n_lora
    lora_mb  = n_lora * 4 / 1024**2

    task_cids  = [list(range(10)), list(range(10)), list(range(15))]
    proto_mats = [
        F.normalize(torch.randn(len(c), FEAT_DIM, device=device), dim=1)
        for c in task_cids
    ]
    proto_mb = sum(len(c) * FEAT_DIM * 4 for c in task_cids) / 1024**2
    ac = torch.amp.autocast(device_type=device, enabled=(device != 'cpu'), dtype=dtype)

    @torch.no_grad()
    def fwd_3p(x):
        best_sim   = torch.full((x.size(0),), -1e9, device=device)
        best_class = torch.zeros(x.size(0), dtype=torch.long, device=device)
        for t in range(N_TASKS):
            hs = register_lora_hooks(model, lora_sets[t], ADAPT_STAGES)
            with ac:
                out   = model.model.convnext(pixel_values=x)
                feats = out.pooler_output if out.pooler_output is not None \
                        else out.last_hidden_state.mean((-2, -1))
            remove_lora_hooks(hs)
            feats = F.normalize(feats.float(), dim=1)
            sims  = feats @ proto_mats[t].t()
            mx_s, mx_i = sims.max(dim=1)
            mask = mx_s > best_sim
            best_sim[mask]   = mx_s[mask]
            best_class[mask] = torch.tensor(
                [task_cids[t][i] for i in mx_i.tolist()], device=device)[mask]
        return best_class

    reset_peak(device)
    fwd_3p(torch.randn(BATCH_32, 3, IMG_SIZE, IMG_SIZE, device=device)); sync(device)
    peak = peak_mb(device)

    means_1, means_32 = [], []
    for _ in range(n_runs):
        m1,  _ = timeit(fwd_3p, dummy(BATCH_1,  device), N_WARMUP, N_TIMED, device)
        m32, _ = timeit(fwd_3p, dummy(BATCH_32, device), N_WARMUP, N_TIMED, device)
        means_1.append(m1); means_32.append(m32)

    ms1  = (np.mean(means_1),  np.std(means_1))
    ms32 = (np.mean(means_32), np.std(means_32))
    print(f'  ms/b1={ms1[0]:.2f}±{ms1[1]:.2f}  '
          f'ms/b32={ms32[0]:.2f}±{ms32[1]:.2f}  peak={peak:.0f}MB')
    print(f'  total={n_total:,}  cil_updated={n_cil:,} (LoRA, {lora_mb:.2f}MB)  '
          f'GMACs={g:.2f}  protos={proto_mb:.3f}MB')

    return dict(method='InfLoRA',
                ms_b1=ms1[0], std_b1=ms1[1],
                ms_b32=ms32[0], std_b32=ms32[1],
                peak_mb=peak, n_total=n_total, n_cil=n_cil,
                gmacs=g, adapter_mb=lora_mb, buffer_mb=proto_mb,
                fwd=fwd_3p)


def profile_ease(device: str, dtype: torch.dtype, n_runs: int) -> dict:
    print('\n[EASE (Class-IL)]')
    model = load_backbone()
    n_total, _ = count_params(model)
    g = gmacs(model)
    model = prepare(model.eval(), device, dtype)

    adapters = [
        prepare(TaskAdapterSet(adapt_stages=ADAPT_STAGES, bottleneck_dim=64).eval(),
                device, dtype)
        for _ in range(N_TASKS)
    ]
    n_adapters = sum(sum(p.numel() for p in a.parameters()) for a in adapters)
    n_cil      = n_adapters
    adapt_mb   = n_adapters * 4 / 1024**2

    task_cids   = [list(range(10)), list(range(10)), list(range(15))]
    proto_mats  = [
        F.normalize(torch.randn(len(c), FEAT_DIM, device=device), dim=1)
        for c in task_cids
    ]
    proto_mb = sum(len(c) * FEAT_DIM * 4 for c in task_cids) / 1024**2
    ac = torch.amp.autocast(device_type=device, enabled=(device != 'cpu'), dtype=dtype)

    hooks_0 = register_adapter_hooks(model, adapters[0], tuple(ADAPT_STAGES))

    @torch.no_grad()
    def fwd_1p(x):
        with ac:
            out = model.model.convnext(pixel_values=x)
            return out.pooler_output if out.pooler_output is not None \
                   else out.last_hidden_state.mean((-2, -1))

    m1_1p,  _ = timeit(fwd_1p, dummy(BATCH_1,  device), N_WARMUP, N_TIMED, device)
    m32_1p, _ = timeit(fwd_1p, dummy(BATCH_32, device), N_WARMUP, N_TIMED, device)
    remove_ease_hooks(hooks_0)

    hook_t = []
    for _ in range(N_TIMED):
        t0 = time.perf_counter()
        for t in range(N_TASKS):
            hs = register_adapter_hooks(model, adapters[t], tuple(ADAPT_STAGES))
            remove_ease_hooks(hs)
        hook_t.append((time.perf_counter() - t0) * 1000)
    ms_hook = float(np.mean(hook_t))

    @torch.no_grad()
    def fwd_3p(x):
        best_sim   = torch.full((x.size(0),), -1e9, device=device)
        best_class = torch.zeros(x.size(0), dtype=torch.long, device=device)
        for t in range(N_TASKS):
            hs = register_adapter_hooks(model, adapters[t], tuple(ADAPT_STAGES))
            with ac:
                out   = model.model.convnext(pixel_values=x)
                feats = out.pooler_output if out.pooler_output is not None \
                        else out.last_hidden_state.mean((-2, -1))
            remove_ease_hooks(hs)
            feats = F.normalize(feats.float(), dim=1)
            sims  = feats @ proto_mats[t].t()
            mx_s, mx_i = sims.max(dim=1)
            mask = mx_s > best_sim
            best_sim[mask]   = mx_s[mask]
            best_class[mask] = torch.tensor(
                [task_cids[t][i] for i in mx_i.tolist()], device=device)[mask]
        return best_class

    reset_peak(device)
    fwd_3p(torch.randn(BATCH_32, 3, IMG_SIZE, IMG_SIZE, device=device)); sync(device)
    peak = peak_mb(device)

    means_1, means_32 = [], []
    for _ in range(n_runs):
        m1,  _ = timeit(fwd_3p, dummy(BATCH_1,  device), N_WARMUP, N_TIMED, device)
        m32, _ = timeit(fwd_3p, dummy(BATCH_32, device), N_WARMUP, N_TIMED, device)
        means_1.append(m1); means_32.append(m32)

    ms1  = (np.mean(means_1),  np.std(means_1))
    ms32 = (np.mean(means_32), np.std(means_32))
    ovr  = ms32[0] / m32_1p

    print(f'  1-pass:  {m1_1p:.2f} ms/b1  {m32_1p:.2f} ms/b32')
    print(f'  3-pass:  {ms1[0]:.2f}±{ms1[1]:.2f} ms/b1  '
          f'{ms32[0]:.2f}±{ms32[1]:.2f} ms/b32  ×{ovr:.2f} overhead')
    print(f'  peak={peak:.0f}MB  hook_overhead={ms_hook:.2f}ms ({ms_hook/ms32[0]*100:.1f}%)')
    print(f'  total={n_total:,}  cil_updated={n_cil:,} (adapters, {adapt_mb:.2f}MB)  '
          f'GMACs={g:.2f}  protos={proto_mb:.3f}MB '
          f'({sum(len(c) for c in task_cids)} cls × {FEAT_DIM} dim)')

    return dict(method='EASE (Class-IL)',
                ms_b1=ms1[0], std_b1=ms1[1],
                ms_b32=ms32[0], std_b32=ms32[1],
                ms_1p_b32=m32_1p, ms_hook=ms_hook, overhead=ovr,
                peak_mb=peak, n_total=n_total, n_cil=n_cil,
                gmacs=g, adapter_mb=adapt_mb, buffer_mb=proto_mb,
                fwd=fwd_3p)


def run_e2e(methods: Dict[str, Callable], device: str, dtype: torch.dtype):
    from torch.utils.data import DataLoader
    from torchvision import transforms
    from torchvision.datasets import ImageFolder

    if not E2E_DATASET.exists():
        print(f'\n[E2E] Dataset not found: {E2E_DATASET}')
        return

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    dataset = ImageFolder(str(E2E_DATASET), transform=transform)
    loader  = DataLoader(dataset, batch_size=E2E_BATCH,
                         shuffle=False, num_workers=0, pin_memory=False)
    n_imgs  = len(dataset)

    print(f'\n{"="*65}')
    print(f'End-to-End  (disk → decode → normalize → GPU → forward)')
    print(f'Dataset: PlantVillage  n={n_imgs}  batch={E2E_BATCH}  '
          f'warmup={E2E_WARMUP}  timed={E2E_TIMED}')
    print(f'{"="*65}')
    print(f"{'Method':<16} {'ms/batch32':>14} {'ms/img':>10}")
    print('-' * 42)

    for name, fwd in methods.items():
        # Warmup
        for i, (imgs, _) in enumerate(loader):
            if i >= E2E_WARMUP: break
            fwd(imgs.to(device)); sync(device)

        # Timed
        batch_times = []
        for i, (imgs, _) in enumerate(loader):
            if i >= E2E_TIMED: break
            t0 = time.perf_counter()
            fwd(imgs.to(device)); sync(device)
            batch_times.append((time.perf_counter() - t0) * 1000)

        arr = np.array(batch_times)
        print(f'  {name:<14} {arr.mean():>9.2f}±{arr.std():<5.2f}'
              f' {arr.mean()/E2E_BATCH:>8.2f}')


def print_summary(results: list, n_runs: int):
    W = 118
    print(f'\n{"="*W}')
    print(f'Inference Profiling — Synthetic  '
          f'(warmup={N_WARMUP}, timed={N_TIMED}, runs={n_runs})')
    print('='*W)
    print(f"{'Method':<20} {'ms/b1':>12} {'ms/b32':>14} "
          f"{'PeakMB':>8} {'Total':>12} {'CIL upd':>10} "
          f"{'GMACs':>7} {'Adapter MB':>11} {'Buffer MB':>10}")
    print('-'*W)
    for r in results:
        g = r['gmacs']
        print(f"  {r['method']:<18} "
              f"{r['ms_b1']:>6.2f}±{r['std_b1']:<5.2f} "
              f"{r['ms_b32']:>7.2f}±{r['std_b32']:<5.2f} "
              f"{r['peak_mb']:>8.0f} "
              f"{r['n_total']:>12,} "
              f"{r['n_cil']:>10,} "
              f"{g if not np.isnan(g) else 'n/a':>7} "
              f"{r['adapter_mb']:>11.3f} "
              f"{r['buffer_mb']:>10.3f}")
    print('='*W)
    print('Пояснение колонок памяти:')
    print('  Adapter MB — дополнительные веса модели (участвуют в forward pass)')
    print('  Buffer MB  — внешнее хранилище (буфер признаков / прототипы, не участвуют в вычислениях)')

    ease = next((r for r in results if 'EASE' in r['method']), None)
    if ease:
        print(f"\n[EASE] 1-pass: {ease['ms_1p_b32']:.2f} ms/b32  →  "
              f"3-pass: {ease['ms_b32']:.2f} ms/b32  (×{ease['overhead']:.2f})")
        print(f"       hook overhead: {ease['ms_hook']:.2f} ms  "
              f"({ease['ms_hook']/ease['ms_b32']*100:.1f}% of 3-pass time)")

    sgfr = next((r for r in results if 'SGFR' in r['method']), None)
    if sgfr and 'ms_ncm' in sgfr:
        print(f"\n[SGFR] NCM lookup: {sgfr['ms_ncm']:.3f} ms/b32 "
              f"= {sgfr['ms_ncm']/sgfr['ms_b32']*100:.1f}% of inference time")


def save_results(results: list, device: str):
    out = ROOT / 'reports' / 'inference_profiling.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = {'fwd'}
    clean = [{k: v for k, v in r.items() if k not in skip} for r in results]
    with open(out, 'w') as f:
        json.dump({'device': device, 'results': clean}, f, indent=2)
    print(f'\n[OK] Results saved: {out}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs',   type=int, default=1,
                        help='Independent timing runs (default: 1)')
    parser.add_argument('--no-e2e', action='store_true',
                        help='Skip end-to-end profiling')
    args = parser.parse_args()

    device = get_device()
    dtype  = get_dtype(device)
    ipex_s = f'IPEX {ipex.__version__}' if _HAS_IPEX else 'no IPEX'

    print(f'Device: {device}  dtype: {dtype}  [{ipex_s}]')
    print(f'warmup={N_WARMUP}  timed={N_TIMED}  runs={args.runs}')
    if device == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')

    try:
        from src.utils.energy_meter import EnergyMeter
        _energy_available = True
    except Exception:
        _energy_available = False

    print('Warming up GPU...')
    _wm = load_backbone()
    _wm = prepare(_wm.eval(), device, dtype)
    _ac = torch.amp.autocast(device_type=device, enabled=(device != 'cpu'), dtype=dtype)
    with torch.no_grad():
        for _ in range(200):
            with _ac: _wm(torch.randn(BATCH_32, 3, IMG_SIZE, IMG_SIZE, device=device))
    sync(device)
    del _wm
    print('GPU warmed up.\n')

    def measure_energy_b32(fwd) -> dict:
        d = dummy(BATCH_32, device)
        for _ in range(N_WARMUP):
            fwd(d()); sync(device)
        em = EnergyMeter(interval=0.5)
        em.start()
        for _ in range(N_TIMED):
            fwd(d()); sync(device)
        eng = em.stop()
        return {
            'mean_power_w':  eng.mean_power_w,
            'energy_j':      eng.energy_j,
            'duration_s':    eng.duration_s,
            'n_samples':     N_TIMED * BATCH_32,
            'mj_per_image':  eng.energy_j / (N_TIMED * BATCH_32) * 1000,
        }

    def profile_and_measure(fn, *a, **kw):
        r = fn(*a, **kw)
        if _energy_available:
            print('  Energy b32 ...', end=' ', flush=True)
            e32 = measure_energy_b32(r['fwd'])
            r['energy_b32'] = e32
            mj_b1 = e32['mean_power_w'] * r['ms_b1'] / 1000 * 1000  # mJ/img
            r['energy_b1'] = {
                'mean_power_w': e32['mean_power_w'],
                'mj_per_image': mj_b1,
                'derived':      True,
            }
            print(f"{e32['mean_power_w']:.1f}W  "
                  f"b32={e32['mj_per_image']:.2f} mJ/img  "
                  f"b1={mj_b1:.2f} mJ/img (derived)")
        return r

    results = [
        profile_and_measure(profile_naive_ft, device, dtype, args.runs),
        profile_and_measure(profile_ewc,      device, dtype, args.runs),
        profile_and_measure(profile_sgfr,     device, dtype, args.runs),
        profile_and_measure(profile_ease,     device, dtype, args.runs),
        profile_and_measure(profile_inflora,  device, dtype, args.runs),
    ]

    print_summary(results, args.runs)
    save_results(results, device)

    if not args.no_e2e:
        run_e2e(
            methods={r['method']: r['fwd'] for r in results},
            device=device,
            dtype=dtype,
        )


if __name__ == '__main__':
    main()
