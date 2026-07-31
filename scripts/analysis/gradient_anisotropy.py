
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.label_encoder import UnifiedLabelEncoder
from src.data.tomato_dataset import TomatoDataset, create_transforms, train_val_test_split
from src.models.convnext_model import TomatoConvNeXt

# ConvNeXt-Tiny layout
BLOCKS_PER_STAGE = {0: 3, 1: 3, 2: 9, 3: 3}

LE_PATH = ROOT / 'checkpoints' / 'stage1' / 'label_encoder.json'

# Config helpers

DEFAULT_CONFIG = ROOT / 'configs' / 'analysis' / 'gradient_anisotropy.yaml'


def load_config(path: Path) -> dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


# Device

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


# Model loading

def load_model(ckpt_path: Path, device: str) -> TomatoConvNeXt:
    le = UnifiedLabelEncoder()
    le.load(LE_PATH)
    model = TomatoConvNeXt(num_classes=le.num_classes, pretrained=False)
    ckpt = torch.load(str(ckpt_path), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    # Freeze everything
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    print(f'[OK] Checkpoint loaded: {ckpt_path}')
    return model


# Data loaders

def build_loaders(cfg: dict) -> dict:
    dc = cfg['data']
    le = UnifiedLabelEncoder()
    le.load(LE_PATH)
    tf = create_transforms(image_size=dc['image_size'], is_training=False)
    bs = dc['batch_size']
    nw = dc['num_workers']

    pv_ds = TomatoDataset(str(ROOT / dc['plantvillage_dir']), le, transform=tf)
    pv_train, _, _ = train_val_test_split(
        pv_ds,
        train_ratio=dc['pv_train_ratio'],
        val_ratio=dc['pv_val_ratio'],
        test_ratio=dc['pv_test_ratio'],
        seed=dc['pv_split_seed'],
    )
    pv_loader = DataLoader(pv_train, batch_size=bs, shuffle=False, num_workers=nw)

    pd_ds = TomatoDataset(str(ROOT / dc['plantdoc_dir'] / 'train'), le, transform=tf)
    pd_loader = DataLoader(pd_ds, batch_size=bs, shuffle=False, num_workers=nw)

    tv_ds = TomatoDataset(str(ROOT / dc['tomatovillage_dir'] / 'train'), le, transform=tf)
    tv_loader = DataLoader(tv_ds, batch_size=bs, shuffle=False, num_workers=nw)

    return {
        'PlantVillage': pv_loader,
        'PlantDoc':     pd_loader,
        'TomatoVillage': tv_loader,
    }


# Gradient accumulation

def accumulate_gradients(
    model: TomatoConvNeXt,
    loader: DataLoader,
    target_layer: nn.Linear,
    device: str,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    # Temporarily enable grad only on this layer's weight
    target_layer.weight.requires_grad = True
    if target_layer.weight.grad is not None:
        target_layer.weight.grad.zero_()

    criterion = nn.CrossEntropyLoss()
    n_batches = 0

    model.eval()
    for batch in loader:
        if len(batch) == 3:
            imgs, labels, _ = batch
        else:
            imgs, labels = batch
        imgs   = imgs.to(device)
        labels = labels.to(device)

        if device == 'xpu' and amp_enabled:
            with torch.amp.autocast('xpu', enabled=True, dtype=amp_dtype):
                logits = model(imgs)
                loss   = criterion(logits, labels)
        else:
            logits = model(imgs)
            loss   = criterion(logits, labels)

        loss.backward()
        n_batches += 1

    if n_batches == 0:
        target_layer.weight.requires_grad = False
        return np.zeros(
            (target_layer.weight.shape[0], target_layer.weight.shape[1]),
            dtype=np.float32
        )

    G = target_layer.weight.grad.detach().float().cpu().numpy() / n_batches

    # Clean up
    target_layer.weight.grad = None
    target_layer.weight.requires_grad = False

    return G


# SVD metrics

def compute_svd_metrics(G: np.ndarray, threshold: float, max_sv: int) -> dict:
    """Compute singular values and derived metrics for gradient matrix G."""
    # Truncated SVD for efficiency
    k = min(G.shape[0], G.shape[1], max_sv) if max_sv > 0 else min(G.shape)
    _, sv, _ = np.linalg.svd(G, full_matrices=False)
    sv = sv[:k]

    sv2     = sv ** 2
    total   = sv2.sum()
    cumvar  = np.cumsum(sv2) / (total + 1e-12)

    k_star = int(np.searchsorted(cumvar, threshold)) + 1
    k_star = min(k_star, len(sv))

    ar = float(sv[0]) / (float(sv.mean()) + 1e-12)

    return {
        'singular_values': sv,
        'cumvar':          cumvar,
        'k_star':          k_star,
        'ar':              ar,
        'total_sv_energy': float(total),
    }


# Main analysis loop

def run_analysis(cfg: dict) -> dict:
    device = resolve_device(cfg['device'])
    print(f'[INFO] Device: {device}')

    ckpt_path = ROOT / cfg['checkpoint']
    model = load_model(ckpt_path, device)
    loaders = build_loaders(cfg)

    target_stages = cfg['target_stages']
    target_layers = cfg['target_layers']
    threshold = cfg['cum_var_threshold']
    max_sv    = cfg['max_singular_values']

    amp_enabled = cfg['amp']['enabled']
    amp_dtype   = torch.bfloat16 if cfg['amp']['dtype'] == 'bfloat16' else torch.float16

    # results[dataset][layer_key] = dict with sv, cumvar, k_star, ar
    results = {ds: {} for ds in loaders}

    datasets = list(loaders.keys())
    n_ds = len(datasets)

    # Build ordered list of (layer_key, pwconv_module)
    layer_list = []
    for s in target_stages:
        stage = model.model.convnext.encoder.stages[s]
        for b in range(BLOCKS_PER_STAGE[s]):
            block = stage.layers[b]
            if 'p1' in target_layers:
                layer_list.append((f's{s}b{b}_p1', block.pwconv1))
            if 'p2' in target_layers:
                layer_list.append((f's{s}b{b}_p2', block.pwconv2))

    n_layers = len(layer_list)
    total_runs = n_ds * n_layers
    run_idx = 0

    for ds_name, loader in loaders.items():
        for key, layer in layer_list:
            run_idx += 1
            print(f'[{run_idx}/{total_runs}] {ds_name} / {key} ...', end=' ', flush=True)
            t0 = time.time()
            G = accumulate_gradients(model, loader, layer, device, amp_enabled, amp_dtype)
            metrics = compute_svd_metrics(G, threshold, max_sv)
            results[ds_name][key] = metrics
            print(f'k*={metrics["k_star"]:3d}  AR={metrics["ar"]:6.2f}  '
                  f'({time.time()-t0:.1f}s)')

    return results, [k for k, _ in layer_list]


# Plotting

def plot_results(results: dict, layer_keys: list, cfg: dict, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[ERROR] matplotlib not found — skipping plots')
        return

    oc = cfg['output']
    dpi = oc['dpi']
    datasets = list(results.keys())
    colors = {'PlantVillage': '#2C7BB6', 'PlantDoc': '#E07B54', 'TomatoVillage': '#27AE60'}

    if oc.get('plot_spectra', True):
        n_layers = len(layer_keys)
        n_cols = min(6, n_layers)
        n_rows = (n_layers + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(3.5 * n_cols, 3.0 * n_rows))
        axes = np.array(axes).flatten()
        for idx, key in enumerate(layer_keys):
            ax = axes[idx]
            for ds in datasets:
                sv = results[ds][key]['singular_values']
                ax.semilogy(range(1, len(sv) + 1), sv,
                            label=ds, color=colors[ds], linewidth=1.5)
            ax.set_title(key, fontsize=7)
            ax.set_xlabel('rank', fontsize=7)
            ax.set_ylabel('σ', fontsize=7)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
        for idx in range(len(layer_keys), len(axes)):
            axes[idx].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower right', fontsize=9, ncol=len(datasets))
        fig.suptitle('Gradient singular value spectra (log scale)', fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / 'gradient_spectra.png', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print(f'[OK] gradient_spectra.png')

    if oc.get('plot_cumvar', True):
        threshold = cfg['cum_var_threshold']
        n_cols = min(6, len(layer_keys))
        n_rows = (len(layer_keys) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols,
                                 figsize=(3.5 * n_cols, 3.0 * n_rows))
        axes = np.array(axes).flatten()
        for idx, key in enumerate(layer_keys):
            ax = axes[idx]
            for ds in datasets:
                cv  = results[ds][key]['cumvar']
                k_s = results[ds][key]['k_star']
                ax.plot(range(1, len(cv) + 1), cv,
                        label=ds, color=colors[ds], linewidth=1.5)
                ax.axvline(k_s, color=colors[ds], linestyle='--',
                           linewidth=0.8, alpha=0.7)
            ax.axhline(threshold, color='#888888', linestyle=':', linewidth=1.0)
            ax.set_title(key, fontsize=7)
            ax.set_xlabel('k', fontsize=7)
            ax.set_ylabel('cumvar', fontsize=7)
            ax.set_ylim(0, 1.05)
            ax.tick_params(labelsize=6)
            ax.grid(True, alpha=0.3)
        for idx in range(len(layer_keys), len(axes)):
            axes[idx].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower right', fontsize=9, ncol=len(datasets))
        fig.suptitle(f'Cumulative variance (threshold={threshold})', fontsize=11)
        fig.tight_layout()
        fig.savefig(out_dir / 'cumvar.png', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print(f'[OK] cumvar.png')

    if oc.get('plot_k_heatmap', True):
        _plot_heatmap(results, layer_keys, datasets, 'k_star',
                      'k* (effective rank, 90% var)', out_dir / 'k_star_heatmap.png', dpi)

    if oc.get('plot_ar_heatmap', True):
        _plot_heatmap(results, layer_keys, datasets, 'ar',
                      'Anisotropy Ratio σ₁/mean(σ)', out_dir / 'ar_heatmap.png', dpi)


def _plot_heatmap(results, layer_keys, datasets, metric_key, title, path, dpi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    data = np.array([
        [results[ds][key][metric_key] for key in layer_keys]
        for ds in datasets
    ])   # (n_datasets, n_layers)

    fig, ax = plt.subplots(figsize=(max(8, len(layer_keys) * 0.6), 3.5))
    im = ax.imshow(data, aspect='auto', cmap='YlOrRd')
    ax.set_yticks(range(len(datasets)))
    ax.set_yticklabels(datasets, fontsize=9)
    ax.set_xticks(range(len(layer_keys)))
    ax.set_xticklabels(layer_keys, fontsize=7, rotation=45, ha='right')
    ax.set_title(title, fontsize=11)
    for i in range(len(datasets)):
        for j in range(len(layer_keys)):
            v = data[i, j]
            fmt = f'{v:.0f}' if metric_key == 'k_star' else f'{v:.1f}'
            ax.text(j, i, fmt, ha='center', va='center', fontsize=6.5,
                    color='white' if v > data.max() * 0.65 else '#111111')
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {path.name}')


# Console summary

def print_summary(results: dict, layer_keys: list):
    datasets = list(results.keys())
    col_w = 12

    header = f"{'Layer':<20}" + ''.join(
        f"{'k* '+ds[:2]:>{col_w}}{'AR '+ds[:2]:>{col_w}}" for ds in datasets
    )
    print('\n' + '═' * len(header))
    print('Gradient Anisotropy Summary')
    print('═' * len(header))
    print(header)
    print('─' * len(header))
    for key in layer_keys:
        row = f'{key:<20}'
        for ds in datasets:
            m = results[ds][key]
            row += f"{m['k_star']:>{col_w}}{m['ar']:>{col_w}.2f}"
        print(row)
    print('─' * len(header))


# Save text table

def save_table(results: dict, layer_keys: list, out_dir: Path):
    datasets = list(results.keys())
    lines = ['Gradient Anisotropy Summary\n']
    lines.append(f"{'Layer':<20}" +
                 ''.join(f"{'k*('+ds[:2]+')':>10}{'AR('+ds[:2]+')':>10}" for ds in datasets) + '\n')
    lines.append('─' * (20 + 20 * len(datasets)) + '\n')
    for key in layer_keys:
        row = f'{key:<20}'
        for ds in datasets:
            m = results[ds][key]
            row += f"{m['k_star']:>10}{m['ar']:>10.3f}"
        lines.append(row + '\n')
    with open(out_dir / 'summary_table.txt', 'w', encoding='utf-8') as f:
        f.writelines(lines)
    print('[OK] summary_table.txt')


# Save numpy arrays

def save_npy(results: dict, layer_keys: list, out_dir: Path):
    npy_dir = out_dir / 'npy'
    npy_dir.mkdir(exist_ok=True)
    for ds in results:
        for key in layer_keys:
            sv   = results[ds][key]['singular_values']
            cvar = results[ds][key]['cumvar']
            tag  = f'{ds}_{key}'
            np.save(npy_dir / f'{tag}_sv.npy',    sv)
            np.save(npy_dir / f'{tag}_cumvar.npy', cvar)
    print(f'[OK] Numpy arrays saved to {npy_dir}')


# Entry point

def main():
    parser = argparse.ArgumentParser(description='Gradient Anisotropy Analysis')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Path to YAML config')
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ROOT / cfg['output']['dir']
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    results, layer_keys = run_analysis(cfg)
    print(f'\n[INFO] Analysis complete in {time.time()-t_start:.1f}s')

    print_summary(results, layer_keys)
    save_table(results, layer_keys, out_dir)

    if cfg['output'].get('save_npy', True):
        save_npy(results, layer_keys, out_dir)

    plot_results(results, layer_keys, cfg, out_dir)
    print(f'\n[OK] All outputs saved to {out_dir}')


if __name__ == '__main__':
    main()
