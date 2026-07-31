
import argparse
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.label_encoder import UnifiedLabelEncoder
from src.data.tomato_dataset import TomatoDataset, create_transforms, train_val_test_split
from src.models.convnext_model import TomatoConvNeXt

LE_PATH = ROOT / 'checkpoints' / 'stage1' / 'label_encoder.json'

# Config helpers

DEFAULT_CONFIG = ROOT / 'configs' / 'analysis' / 'principal_angles.yaml'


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
    ckpt  = torch.load(str(ckpt_path), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state, strict=True)
    model = model.to(device)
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
        'PlantVillage':  pv_loader,
        'PlantDoc':      pd_loader,
        'TomatoVillage': tv_loader,
    }


# Feature extraction

def extract_features(
    model: TomatoConvNeXt,
    loader: DataLoader,
    device: str,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    """
    Extract pooler_output (768-dim) for the full dataset.
    Returns float32 numpy array of shape (N, 768).
    """
    all_feats = []
    model.eval()

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 3:
                imgs, _, _ = batch
            else:
                imgs, _ = batch
            imgs = imgs.to(device)

            if device == 'xpu' and amp_enabled:
                with torch.amp.autocast('xpu', enabled=True, dtype=amp_dtype):
                    outputs = model.model.convnext(pixel_values=imgs)
            else:
                outputs = model.model.convnext(pixel_values=imgs)

            feats = outputs.pooler_output.float().cpu().numpy()  # (B, 768)
            all_feats.append(feats)

    return np.concatenate(all_feats, axis=0)   # (N, 768)


# Subspace basis

def compute_subspace_basis(
    F: np.ndarray,
    K: int,
    center: bool,
) -> np.ndarray:
    if center:
        F = F - F.mean(axis=0, keepdims=True)

    # Use randomised SVD for speed when N >> d
    d = F.shape[1]
    K_eff = min(K, F.shape[0], d)

    _, _, Vt = np.linalg.svd(F, full_matrices=False)  # Vt: (min(N,d), d)
    Q = Vt[:K_eff, :].T   # (d, K_eff)

    return Q   # orthonormal columns by construction


# Principal angles

def principal_angles(Q1: np.ndarray, Q2: np.ndarray) -> np.ndarray:
    M = Q1.T @ Q2          # (K1, K2) cross-Gram
    sv = np.linalg.svd(M, compute_uv=False)
    sv = np.clip(sv, -1.0, 1.0)
    angles_rad = np.arccos(sv)
    return np.degrees(angles_rad)


# Main analysis

def run_analysis(cfg: dict):
    device = resolve_device(cfg['device'])
    print(f'[INFO] Device: {device}')

    ckpt_path = ROOT / cfg['checkpoint']
    model = load_model(ckpt_path, device)
    loaders = build_loaders(cfg)

    K       = cfg['subspace_dim']
    center  = cfg['center_features']
    amp_en  = cfg['amp']['enabled']
    amp_dt  = torch.bfloat16 if cfg['amp']['dtype'] == 'bfloat16' else torch.float16

    datasets = list(loaders.keys())

    features = {}
    for ds, loader in loaders.items():
        print(f'[INFO] Extracting features: {ds} ...', end=' ', flush=True)
        t0 = time.time()
        F = extract_features(model, loader, device, amp_en, amp_dt)
        print(f'shape={F.shape}  ({time.time()-t0:.1f}s)')
        features[ds] = F

    bases = {}
    for ds, F in features.items():
        print(f'[INFO] Building subspace basis: {ds} (K={K}) ...', end=' ', flush=True)
        t0 = time.time()
        Q = compute_subspace_basis(F, K, center)
        print(f'Q.shape={Q.shape}  ({time.time()-t0:.1f}s)')
        bases[ds] = Q

    abbrev = {
        'PlantVillage':  'PV',
        'PlantDoc':      'PD',
        'TomatoVillage': 'TV',
    }

    pairs = list(combinations(datasets, 2))
    angles_dict = {}
    for ds1, ds2 in pairs:
        a1 = abbrev.get(ds1, ds1[:2])
        a2 = abbrev.get(ds2, ds2[:2])
        pair_key = f'{a1}-{a2}'
        print(f'[INFO] Principal angles: {pair_key} ...', end=' ', flush=True)
        t0 = time.time()
        theta = principal_angles(bases[ds1], bases[ds2])
        angles_dict[pair_key] = {
            'theta':    theta,
            'theta_mean': float(theta.mean()),
            'theta_1':    float(theta[0]),
            'theta_K':    float(theta[-1]),
            'cos_theta':  np.cos(np.radians(theta)),
            'ds1': ds1,
            'ds2': ds2,
        }
        print(f'θ_mean={theta.mean():.2f}°  θ₁={theta[0]:.2f}°  '
              f'θ_K={theta[-1]:.2f}°  ({time.time()-t0:.1f}s)')

    return features, bases, angles_dict, pairs


# Correlation with forgetting

def compute_forgetting_correlation(angles_dict: dict, forgetting_ref: dict, out_dir: Path, dpi: int):
    pair_keys = ['PV-PD', 'PV-TV', 'PD-TV']
    theta_means = []
    for pk in pair_keys:
        # find matching key case-insensitively
        for k in angles_dict:
            if k.upper() == pk.upper():
                theta_means.append(angles_dict[k]['theta_mean'])
                break

    if len(theta_means) != 3:
        print('[WARN] Could not match all 3 pairs for correlation — skipping')
        return

    print('\nSpearman ρ(θ_mean, forgetting):')
    from scipy.stats import spearmanr

    for method, fvals in forgetting_ref.items():
        valid = [(t, f) for t, f in zip(theta_means, fvals) if f is not None]
        if len(valid) < 2:
            continue
        xs, ys = zip(*valid)
        rho, pval = spearmanr(xs, ys)
        print(f'  {method:8s}: ρ={rho:+.3f}  p={pval:.3f}')

    # Scatter for first method with full data
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5, 4))
        c_map = {'ewc': '#9B59B6', 'lwf': '#27AE60', 'icarl': '#E74C3C'}
        for method, fvals in forgetting_ref.items():
            valid = [(t, f) for t, f in zip(theta_means, fvals) if f is not None]
            if not valid:
                continue
            xs, ys = zip(*valid)
            ax.scatter(xs, ys, label=method, color=c_map.get(method, '#555555'), s=80, zorder=4)
            # trend line
            if len(xs) >= 2:
                z = np.polyfit(xs, ys, 1)
                xrng = np.linspace(min(xs), max(xs), 50)
                ax.plot(xrng, np.polyval(z, xrng),
                        linestyle='--', color=c_map.get(method, '#555555'), alpha=0.6)

        ax.set_xlabel('θ_mean (°) between task subspaces', fontsize=10)
        ax.set_ylabel('Forgetting (%)', fontsize=10)
        ax.set_title('Subspace distance vs. forgetting', fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / 'forgetting_correlation.png', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print(f'[OK] forgetting_correlation.png')
    except Exception as e:
        print(f'[WARN] Could not plot correlation: {e}')


# Plotting

def plot_results(angles_dict: dict, cfg: dict, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[ERROR] matplotlib not found — skipping plots')
        return

    oc  = cfg['output']
    dpi = oc['dpi']
    pairs = list(angles_dict.keys())
    pair_colors = {
        pairs[0]: '#2C7BB6',
        pairs[1]: '#27AE60',
        pairs[2]: '#E07B54',
    } if len(pairs) >= 3 else {p: '#555555' for p in pairs}

    if oc.get('plot_angle_curves', True):
        fig, ax = plt.subplots(figsize=(8, 5))
        for pk, data in angles_dict.items():
            theta = data['theta']
            color = pair_colors.get(pk, '#555555')
            ax.plot(range(1, len(theta) + 1), theta,
                    label=f'{pk}  (μ={data["theta_mean"]:.1f}°)',
                    color=color, linewidth=2.0)
            ax.axhline(data['theta_mean'], color=color, linestyle='--',
                       linewidth=0.8, alpha=0.6)
        ax.set_xlabel('k (angle index)', fontsize=11)
        ax.set_ylabel('θ_k  (degrees)', fontsize=11)
        ax.set_title('Principal angles between task feature subspaces', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / 'angle_curves.png', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print('[OK] angle_curves.png')

    if oc.get('plot_angle_bars', True):
        n = len(pairs)
        metrics = ['theta_1', 'theta_mean', 'theta_K']
        labels  = ['θ₁ (closest)', 'θ_mean', 'θ_K (farthest)']
        x = np.arange(n)
        width = 0.25

        fig, ax = plt.subplots(figsize=(7, 5))
        for mi, (mk, ml) in enumerate(zip(metrics, labels)):
            vals = [angles_dict[p][mk] for p in pairs]
            ax.bar(x + (mi - 1) * width, vals, width,
                   label=ml, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(pairs, fontsize=11)
        ax.set_ylabel('Angle (°)', fontsize=11)
        ax.set_title('Principal angle summary per dataset pair', fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        fig.tight_layout()
        fig.savefig(out_dir / 'angle_summary_bars.png', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print('[OK] angle_summary_bars.png')

    if oc.get('plot_heatmap', True):
        n_pairs = len(pairs)
        fig, axes = plt.subplots(1, n_pairs, figsize=(5 * n_pairs, 5))
        if n_pairs == 1:
            axes = [axes]
        for ax, pk in zip(axes, pairs):
            cos_th = angles_dict[pk]['cos_theta']
            K = len(cos_th)
            mat = cos_th.reshape(1, -1)
            im = ax.imshow(mat, aspect='auto', cmap='RdYlGn',
                           vmin=0.0, vmax=1.0)
            ax.set_yticks([])
            ax.set_xlabel('k', fontsize=9)
            ax.set_title(
                f'{pk}\nθ_mean={angles_dict[pk]["theta_mean"]:.1f}°',
                fontsize=10
            )
            fig.colorbar(im, ax=ax, orientation='horizontal',
                         fraction=0.05, pad=0.15, label='cos(θ_k)')
        fig.suptitle('cos(θ_k) between task feature subspaces  (1=same, 0=orthogonal)',
                     fontsize=11, y=1.02)
        fig.tight_layout()
        fig.savefig(out_dir / 'cosine_heatmaps.png', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print('[OK] cosine_heatmaps.png')


# Console + file summary

def print_and_save_summary(angles_dict: dict, features: dict, bases: dict, out_dir: Path):
    lines = ['Principal Angles Summary\n', '═' * 60 + '\n']
    header = f"{'Pair':<14}  {'θ₁ (°)':>10}  {'θ_mean (°)':>12}  {'θ_K (°)':>10}\n"
    lines.append(header)
    lines.append('─' * 60 + '\n')
    for pk, data in angles_dict.items():
        row = (f"{pk:<14}  "
               f"{data['theta_1']:>10.2f}  "
               f"{data['theta_mean']:>12.2f}  "
               f"{data['theta_K']:>10.2f}\n")
        lines.append(row)
        print(row, end='')
    lines.append('─' * 60 + '\n')

    # Dataset sizes
    lines.append('\nFeature matrix sizes:\n')
    for ds, F in features.items():
        lines.append(f'  {ds}: N={F.shape[0]}, d={F.shape[1]}\n')
        print(f'  {ds}: N={F.shape[0]}, d={F.shape[1]}')

    with open(out_dir / 'summary_table.txt', 'w', encoding='utf-8') as f:
        f.writelines(lines)
    print(f'\n[OK] summary_table.txt')


# Save numpy arrays

def save_npy(features: dict, bases: dict, angles_dict: dict, out_dir: Path):
    npy_dir = out_dir / 'npy'
    npy_dir.mkdir(exist_ok=True)
    for ds, Q in bases.items():
        np.save(npy_dir / f'Q_{ds}.npy', Q)
    for ds, F in features.items():
        np.save(npy_dir / f'features_{ds}.npy', F)
    for pk, data in angles_dict.items():
        np.save(npy_dir / f'theta_{pk}.npy', data['theta'])
        np.save(npy_dir / f'cos_theta_{pk}.npy', data['cos_theta'])
    print(f'[OK] Numpy arrays saved to {npy_dir}')


# Entry point

def main():
    parser = argparse.ArgumentParser(description='Principal Angles Between Task Feature Spaces')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Path to YAML config')
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ROOT / cfg['output']['dir']
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    features, bases, angles_dict, pairs = run_analysis(cfg)
    print(f'\n[INFO] Analysis complete in {time.time()-t_start:.1f}s')

    print('\n' + '═' * 60)
    print('Principal Angles Summary')
    print('═' * 60)
    print_and_save_summary(angles_dict, features, bases, out_dir)

    if cfg['output'].get('save_npy', True):
        save_npy(features, bases, angles_dict, out_dir)

    plot_results(angles_dict, cfg, out_dir)

    # Forgetting correlation
    if 'forgetting_ref' in cfg and cfg['output'].get('plot_correlation', True):
        try:
            compute_forgetting_correlation(
                angles_dict, cfg['forgetting_ref'], out_dir,
                dpi=cfg['output']['dpi']
            )
        except ImportError:
            print('[WARN] scipy not found — skipping Spearman correlation')

    print(f'\n[OK] All outputs saved to {out_dir}')


if __name__ == '__main__':
    main()
