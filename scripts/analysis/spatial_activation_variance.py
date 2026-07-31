
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from src.data.label_encoder import UnifiedLabelEncoder
from src.data.tomato_dataset import TomatoDataset, create_transforms, train_val_test_split
from src.models.convnext_model import TomatoConvNeXt

LE_PATH        = ROOT / 'checkpoints' / 'stage1' / 'label_encoder.json'
DEFAULT_CONFIG = ROOT / 'configs' / 'analysis' / 'spatial_activation_variance.yaml'

STAGE_SHAPE = {2: (14, 14, 384), 3: (7, 7, 768)}   # (H, W, C) approximate

DS_COLORS = {
    'PlantVillage':  '#2C7BB6',
    'PlantDoc':      '#E07B54',
    'TomatoVillage': '#27AE60',
}


def load_config(path: Path) -> dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def resolve_device(cfg_device: str) -> str:
    if cfg_device == 'xpu':
        try:
            import intel_extension_for_pytorch as ipex  # noqa: F401
            if torch.xpu.is_available():
                return 'xpu'
        except ImportError:
            pass
        print('[WARN] XPU not available — falling back to CPU')
        return 'cpu'
    if cfg_device == 'cuda':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return 'cpu'


def load_model(ckpt_path: Path, device: str) -> TomatoConvNeXt:
    le = UnifiedLabelEncoder()
    le.load(LE_PATH)
    model = TomatoConvNeXt(num_classes=le.num_classes, pretrained=False)
    ckpt  = torch.load(str(ckpt_path), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    print(f'[OK] Checkpoint loaded: {ckpt_path.name}')
    return model


def build_loaders(cfg: dict) -> dict:
    dc = cfg['data']
    le = UnifiedLabelEncoder()
    le.load(LE_PATH)
    tf = create_transforms(image_size=dc['image_size'], is_training=False)
    bs = dc['batch_size']
    nw = dc['num_workers']

    pv_ds = TomatoDataset(str(ROOT / dc['plantvillage_dir']), le, transform=tf)
    _, _, pv_test = train_val_test_split(
        pv_ds,
        train_ratio=dc['pv_train_ratio'],
        val_ratio=dc['pv_val_ratio'],
        test_ratio=dc['pv_test_ratio'],
        seed=dc['pv_split_seed'],
    )
    pv_loader = DataLoader(pv_test, batch_size=bs, shuffle=False, num_workers=nw)

    pd_ds = TomatoDataset(str(ROOT / dc['plantdoc_dir'] / 'test'), le, transform=tf)
    pd_loader = DataLoader(pd_ds, batch_size=bs, shuffle=False, num_workers=nw)

    tv_ds = TomatoDataset(str(ROOT / dc['tomatovillage_dir'] / 'test'), le, transform=tf)
    tv_loader = DataLoader(tv_ds, batch_size=bs, shuffle=False, num_workers=nw)

    print(f'[OK] Loaders: PV={len(pv_test)} | PD={len(pd_ds)} | TV={len(tv_ds)} images')
    return {
        'PlantVillage':  pv_loader,
        'PlantDoc':      pd_loader,
        'TomatoVillage': tv_loader,
    }


def register_stage_hook(model: TomatoConvNeXt, stage_idx: int):
    """Register forward hook on stage output. Returns (handle, store_dict)."""
    store = {}

    def hook_fn(module, input, output):
        # Cast to FP32 immediately to avoid BF16 precision accumulation
        store['output'] = output.detach().float()  # [B, C, H, W]

    stage  = model.model.convnext.encoder.stages[stage_idx]
    handle = stage.register_forward_hook(hook_fn)
    return handle, store


def extract_per_class(
    model:      TomatoConvNeXt,
    loader:     DataLoader,
    stage_idx:  int,
    device:     str,
    amp_dtype:  torch.dtype,
) -> tuple[dict, dict]:
    handle, store = register_stage_hook(model, stage_idx)

    per_class_svars   = defaultdict(list)
    per_class_ch_vars = defaultdict(list)

    with torch.no_grad():
        for batch in loader:
            imgs, labels = batch[:2]
            imgs = imgs.to(device)

            with torch.amp.autocast(device_type=device,
                                    enabled=(device != 'cpu'),
                                    dtype=amp_dtype):
                _ = model(imgs)            # triggers hook

            F = store['output']            # [B, C, H, W], FP32, CPU-safe
            B = F.shape[0]

            for i in range(B):
                fi   = F[i]                                    # [C, H, W]
                sv   = fi.var(dim=(-2, -1), unbiased=False)    # [C]
                mean_sv = sv.mean().item()

                cls_id = labels[i].item()
                per_class_svars[cls_id].append(mean_sv)
                per_class_ch_vars[cls_id].append(sv.cpu().numpy())

    handle.remove()
    return dict(per_class_svars), dict(per_class_ch_vars)


def bootstrap_ci(values: list[float], n_resamples: int = 500, ci: float = 0.95) -> tuple:
    arr    = np.array(values)
    means  = [np.mean(arr[np.random.randint(0, len(arr), len(arr))]) for _ in range(n_resamples)]
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return float(lo), float(hi)


def compute_stats(
    per_class_svars:   dict,
    per_class_ch_vars: dict,
    le:                UnifiedLabelEncoder,
    n_bootstrap:       int,
) -> dict:
    stats = {}
    id2name = le.idx_to_class

    for cls_id, svars in per_class_svars.items():
        cls_name = id2name.get(cls_id, f'class_{cls_id}')
        arr = np.array(svars)
        n   = len(arr)

        ch_mat   = np.stack(per_class_ch_vars[cls_id])     # [n, C]
        mean_ch  = ch_mat.mean(axis=0).tolist()
        std_ch   = ch_mat.std(axis=0, ddof=1 if n > 1 else 0).tolist()

        stats[cls_name] = {
            'class_id':        cls_id,
            'n':               n,
            'mean_spatial_var': float(arr.mean()),
            'std_spatial_var':  float(arr.std(ddof=1) if n > 1 else 0.0),
            'bootstrap_ci_95':  bootstrap_ci(svars, n_resamples=n_bootstrap),
            'mean_channel_var': mean_ch,
            'std_channel_var':  std_ch,
        }

    return stats


def plot_bars(all_stats: dict, stage_idx: int, small_threshold: int, out_dir: Path, dpi: int):
    """Bar chart: mean spatial variance per class, one column per dataset."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    datasets = list(all_stats.keys())
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 6))
    if len(datasets) == 1:
        axes = [axes]

    fig.suptitle(
        f'Spatial Activation Variance — Stage {stage_idx}  '
        f'({"14×14" if stage_idx == 2 else "7×7"}, '
        f'{STAGE_SHAPE[stage_idx][2]}ch)',
        fontsize=13, fontweight='bold', y=1.01,
    )

    for ax, ds_name in zip(axes, datasets):
        stats = all_stats[ds_name]
        if not stats:
            ax.set_title(ds_name)
            continue

        # Sort descending by mean_spatial_var
        items   = sorted(stats.items(), key=lambda x: x[1]['mean_spatial_var'], reverse=True)
        names   = [it[0].replace('Tomato_', '').replace('Tomato__', '') for it, _ in
                   [(it, v) for it, v in items]]
        means   = [v['mean_spatial_var'] for _, v in items]
        stds    = [v['std_spatial_var']  for _, v in items]
        ns      = [v['n']                for _, v in items]
        small   = [n < small_threshold   for n   in ns]
        color   = DS_COLORS.get(ds_name, '#555555')

        bars = ax.bar(
            range(len(names)), means, yerr=stds,
            color=color, alpha=0.75, capsize=4, error_kw={'linewidth': 1},
        )
        # Hatch small-n bars
        for bar, is_small in zip(bars, small):
            if is_small:
                bar.set_hatch('//')
                bar.set_edgecolor('black')

        # Annotate n=X above each bar
        for idx, (bar, n) in enumerate(zip(bars, ns)):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (stds[idx] or 0) + 0.001,
                f'n={n}', ha='center', va='bottom', fontsize=7, color='#444',
            )

        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=40, ha='right', fontsize=8)
        ax.set_title(f'{ds_name}  (total n={sum(ns)})', fontsize=10)
        ax.set_ylabel('Mean spatial variance' if ds_name == datasets[0] else '')
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))
        ax.grid(axis='y', linewidth=0.5, alpha=0.6)

        if any(small):
            from matplotlib.patches import Patch
            ax.legend(
                handles=[Patch(facecolor=color, alpha=0.75, hatch='//', label=f'n < {small_threshold}')],
                fontsize=8, loc='upper right',
            )

    plt.tight_layout()
    out = out_dir / f'stage{stage_idx}_bars.png'
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {out.name}')


def plot_heatmap(all_stats: dict, stage_idx: int, top_k: int, out_dir: Path, dpi: int):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    datasets = list(all_stats.keys())
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 8))
    if len(datasets) == 1:
        axes = [axes]

    fig.suptitle(
        f'Per-Channel Spatial Variance — Stage {stage_idx}  (top {top_k} channels)',
        fontsize=12, fontweight='bold', y=1.01,
    )

    for ax, ds_name in zip(axes, datasets):
        stats = all_stats[ds_name]
        if not stats:
            ax.set_title(ds_name); continue

        items    = sorted(stats.items(), key=lambda x: x[1]['mean_spatial_var'], reverse=True)
        names    = [it.replace('Tomato_', '').replace('Tomato__', '') for it, _ in items]
        ch_mats  = np.stack([v['mean_channel_var'] for _, v in items])  # [n_cls, C]

        # Select top-K channels globally by max across classes
        ch_peak = ch_mats.max(axis=0)                         # [C]
        top_idx = np.argsort(ch_peak)[::-1][:top_k]
        M       = ch_mats[:, top_idx]                         # [n_cls, top_k]

        # Row-normalise: divide each row by its max (so relative patterns are visible)
        row_max = M.max(axis=1, keepdims=True)
        row_max[row_max == 0] = 1.0
        M = M / row_max

        im = ax.imshow(M, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel('Channel index (top-K by peak variance)', fontsize=8)
        ax.set_xticks(range(0, top_k, 10))
        ax.set_xticklabels(top_idx[::10], fontsize=7, rotation=45)
        ax.set_title(ds_name, fontsize=10)
        plt.colorbar(im, ax=ax, label='Norm. spatial var', fraction=0.046, pad=0.04)

    plt.tight_layout()
    out = out_dir / f'stage{stage_idx}_channel_heatmap.png'
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {out.name}')


def save_table(all_results: dict, out_dir: Path):
    lines = []
    for ds_name, stages in all_results.items():
        lines.append(f'\n{"="*70}')
        lines.append(f'  Dataset: {ds_name}')
        lines.append('='*70)
        for stage_idx, stats in stages.items():
            lines.append(f'\n  Stage {stage_idx}  ({STAGE_SHAPE[stage_idx][0]}×{STAGE_SHAPE[stage_idx][1]}, {STAGE_SHAPE[stage_idx][2]}ch):')
            lines.append(f"  {'Class':<40} {'n':>4}  {'mean_sv':>12}  {'std_sv':>10}")
            lines.append('  ' + '-'*68)
            for cls_name, s in sorted(stats.items(),
                                      key=lambda x: x[1]['mean_spatial_var'],
                                      reverse=True):
                lines.append(
                    f"  {cls_name:<40} {s['n']:>4}  "
                    f"{s['mean_spatial_var']:>12.6f}  {s['std_spatial_var']:>10.6f}"
                )

    table = '\n'.join(lines)
    print(table)
    out = out_dir / 'summary_table.txt'
    with open(out, 'w', encoding='utf-8') as f:
        f.write(table + '\n')
    print(f'\n[OK] {out.name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    args   = parser.parse_args()

    cfg    = load_config(Path(args.config))
    device = resolve_device(cfg['device'])
    amp_en = cfg['amp']['enabled']
    amp_dt = torch.bfloat16 if cfg['amp']['dtype'] == 'bfloat16' else torch.float16
    if not amp_en or device == 'cpu':
        amp_dt = torch.float32

    out_dir     = ROOT / cfg['output']['dir']
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi         = cfg['output']['dpi']
    stages      = cfg['target_stages']
    top_k       = cfg['top_k_channels']
    n_bootstrap = cfg['bootstrap_resamples']
    small_thr   = cfg['small_class_threshold']

    print(f'Device: {device}  |  dtype: {amp_dt}  |  stages: {stages}')

    model   = load_model(ROOT / cfg['checkpoint'], device)
    loaders = build_loaders(cfg)

    le = UnifiedLabelEncoder()
    le.load(LE_PATH)

    # all_results[ds_name][stage_idx] = stats_dict
    all_results = {ds: {} for ds in loaders}

    for stage_idx in stages:
        H, W, C = STAGE_SHAPE[stage_idx]
        print(f'\n── Stage {stage_idx}  ({H}×{W}, {C}ch) ──────────────────────────')

        stage_stats = {}

        for ds_name, loader in loaders.items():
            t0 = time.time()
            print(f'  [{ds_name}] extracting...', end=' ', flush=True)

            sv_raw, ch_raw = extract_per_class(
                model, loader, stage_idx, device, amp_dt,
            )
            stats = compute_stats(sv_raw, ch_raw, le, n_bootstrap)
            print(f'{len(stats)} classes  {time.time()-t0:.1f}s')

            all_results[ds_name][stage_idx] = stats
            stage_stats[ds_name] = stats

        plot_bars(stage_stats, stage_idx, small_thr, out_dir, dpi)
        plot_heatmap(stage_stats, stage_idx, top_k, out_dir, dpi)

    json_out = out_dir / 'spatial_variance_stats.json'
    with open(json_out, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f'\n[OK] {json_out.name}')

    save_table(all_results, out_dir)


if __name__ == '__main__':
    main()
