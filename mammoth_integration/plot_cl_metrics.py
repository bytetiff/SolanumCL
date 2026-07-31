"""
CL-specific metrics visualization (beyond accuracy):
  1. BWT per method — strip + box
  2. Per-task Forgetting — F(PV) and F(PD) grouped bars
  3. Stability-Plasticity scatter — Avg Acc vs BWT (each run = 1 point)
  4. Training time per method

Usage:
    python mammoth_integration/plot_cl_metrics.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parent.parent
MAMMOTH_DIR = ROOT / 'reports' / 'mammoth'
OUT_PNG = ROOT / 'reports' / 'plots' / 'cl_metrics.png'
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

METHODS      = ['seq', 'ewc', 'lwf', 'icarl', 'ease', 'inflora']
METHOD_LABELS = {'seq': 'Naive FT\n(Sequential)', 'ewc': 'EWC', 'lwf': 'LwF',
                 'icarl': 'iCaRL', 'ease': 'EASE\n(ConvNeXt)',
                 'inflora': 'InfLoRA\n(ConvNeXt)'}
COLORS        = {'seq': '#E07B54', 'ewc': '#9B59B6', 'lwf': '#27AE60',
                 'icarl': '#E74C3C', 'ease': '#1ABC9C', 'inflora': '#F39C12'}

# Sequential baseline from aggregate_metrics.txt (10 runs, mean ± std)
# Individual run data not stored — represented as mean ± std reference
SEQ_STATS = {
    'bwt':      {'mean': -12.94364, 'std': 5.94123},
    'f_pv':     {'mean':  6.49334,  'std': 3.48147},
    'f_pd':     {'mean': 19.39394,  'std': 9.27974},
    'avg_acc':  {'mean': 63.35032,  'std': 6.33898},  # (PV+PD+TV)/3
    'elapsed':  {'mean': None,      'std': None},      # not measured
}


def _fmt_mean_std(mean: float, std: float) -> str:
    """Форматирует 'mean±std' для вывода в консоль."""
    return f'{mean:+.2f}±{std:.2f}'


def load(method: str) -> list:
    path = MAMMOTH_DIR / f'{method}_results.json'
    if not path.exists():
        raise FileNotFoundError(f'Results not found: {path}')
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def plot():
    all_data = {m: load(m) for m in METHODS if m != 'seq'}

    plt.rcParams.update({
        'font.size': 10,
        'axes.grid': True,
        'grid.alpha': 0.35,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle('Continual Learning metrics  (5 runs per method)',
                 fontsize=13, y=1.01)

    # ── 1. BWT strip + mean bar ───────────────────────────────────────────────
    ax = axes[0, 0]
    x_pos = np.arange(len(METHODS))
    rng = np.random.default_rng(0)
    for xi, method in enumerate(METHODS):
        color = COLORS[method]
        if method == 'seq':
            m = SEQ_STATS['bwt']['mean']
            s = SEQ_STATS['bwt']['std']
            ax.bar(xi, m, width=0.45, color=color, alpha=0.30, zorder=2)
            ax.errorbar(xi, m, yerr=s, fmt='none', color=color,
                        capsize=6, linewidth=2, zorder=5)
            ax.text(xi, m - s - 1.8, f'{m:.2f}%', ha='center',
                    fontsize=9, color=color, fontweight='bold')
            ax.text(xi, 1.5, 'n=10', ha='center', fontsize=7, color='#888888')
        else:
            bwts = [r['bwt'] for r in all_data[method]]
            jitter = rng.uniform(-0.12, 0.12, len(bwts))
            ax.scatter(xi + jitter, bwts, color=color, s=55, zorder=4,
                       edgecolors='white', linewidths=0.6)
            m, s = np.mean(bwts), np.std(bwts, ddof=1)
            ax.bar(xi, m, width=0.45, color=color, alpha=0.30, zorder=2)
            ax.errorbar(xi, m, yerr=s, fmt='none', color=color,
                        capsize=6, linewidth=2, zorder=5)
            if m == 0.0:
                # Zero BWT — label above the zero line so it's visible
                ax.text(xi, 0.6, '0.00%', ha='center',
                        fontsize=9, color=color, fontweight='bold')
            else:
                ax.text(xi, m - s - 1.8, f'{m:.2f}%', ha='center',
                        fontsize=9, color=color, fontweight='bold')

    ax.axhline(0, color='#555555', linewidth=1, linestyle='--', alpha=0.6)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], fontsize=9)
    ax.set_ylabel('BWT (%)')
    ax.set_title('Backward Transfer (BWT)\n'
                 'closer to 0 = less forgetting', fontsize=10)
    ax.annotate('← catastrophic\n   forgetting', xy=(0.05, -11),
                fontsize=8, color='#888888', style='italic')

    # ── 2. Per-task Forgetting: F(PV) and F(PD) ──────────────────────────────
    ax = axes[0, 1]
    bar_w = 0.25
    x_pos2 = np.arange(len(METHODS))

    seq_f = {'PlantVillage': SEQ_STATS['f_pv'], 'PlantDoc': SEQ_STATS['f_pd']}

    for di, (task_key, hatch) in enumerate([
        ('PlantVillage', ''),
        ('PlantDoc',     '//'),
    ]):
        for xi, method in enumerate(METHODS):
            color  = COLORS[method]
            alpha  = 0.85 if di == 0 else 0.45
            offset = (di - 0.5) * bar_w
            if method == 'seq':
                m = seq_f[task_key]['mean']
                s = seq_f[task_key]['std']
            else:
                fvals = [r['forgetting'].get(task_key, 0.0)
                         for r in all_data[method]]
                m, s = np.mean(fvals), np.std(fvals, ddof=1)
            ax.bar(xi + offset, m, bar_w, color=color, alpha=alpha,
                   hatch=hatch, edgecolor='white', label=None)
            ax.errorbar(xi + offset, m, yerr=s, fmt='none',
                        color=color, capsize=4, linewidth=1.5)
            if m == 0.0:
                ax.text(xi + offset, 0.4, '0', ha='center',
                        fontsize=8, color=color, fontweight='bold')

    ax.set_xticks(x_pos2)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS], fontsize=9)
    ax.set_ylabel('Forgetting (%)')
    ax.set_title('Per-task Forgetting\n'
                 'solid = F(PV),  hatched = F(PD)', fontsize=10)

    patches = [
        mpatches.Patch(facecolor='#888888', alpha=0.85, label='F(PlantVillage)'),
        mpatches.Patch(facecolor='#888888', alpha=0.45, hatch='//', label='F(PlantDoc)'),
    ]
    ax.legend(handles=patches, fontsize=8.5, loc='upper right')

    # ── 3. Stability-Plasticity scatter: Avg Acc vs BWT ──────────────────────
    ax = axes[1, 0]
    for method in METHODS:
        color = COLORS[method]
        label = METHOD_LABELS[method].replace('\n', ' ')
        if method == 'seq':
            # Show mean ± std as crosshair (no individual runs)
            m_bwt = SEQ_STATS['bwt']['mean']
            s_bwt = SEQ_STATS['bwt']['std']
            m_acc = SEQ_STATS['avg_acc']['mean']
            s_acc = SEQ_STATS['avg_acc']['std']
            ax.errorbar(m_bwt, m_acc, xerr=s_bwt, yerr=s_acc,
                        fmt='s', color=color, markersize=9, capsize=5,
                        linewidth=1.5, label=label, zorder=4,
                        markeredgecolor='white', markeredgewidth=0.6)
        else:
            runs = all_data[method]
            bwts = [r['bwt']     for r in runs]
            accs = [r['avg_acc'] for r in runs]
            ax.scatter(bwts, accs, color=color, s=80, label=label, zorder=4,
                       edgecolors='white', linewidths=0.8)
            ax.scatter(np.mean(bwts), np.mean(accs), color=color, s=180,
                       marker='*', zorder=5, edgecolors='#333333', linewidths=0.5)

    ax.axvline(0, color='#555555', linewidth=1, linestyle='--', alpha=0.5)

    # Joint Training reference
    ax.scatter([14.13], [92.64], color='#2C7BB6', s=200, marker='D',
               zorder=4, edgecolors='white', linewidths=0.8,
               label='Joint Training (upper bound)')

    ax.set_xlabel('BWT (%)  →  less forgetting', fontsize=10)
    ax.set_ylabel('Avg Accuracy (%)  →  better', fontsize=10)
    ax.set_title('Stability–Plasticity trade-off\n'
                 'dots = individual runs,  ★ = mean,  □ = mean±std', fontsize=10)
    ax.legend(fontsize=8.5, loc='lower right')
    ax.annotate('ideal region', xy=(2, 82), fontsize=8,
                color='#27AE60', style='italic')

    # ── 4. Training time (only SOTA methods — Sequential time not measured) ───
    ax = axes[1, 1]
    sota_methods = [m for m in METHODS if m != 'seq']
    x_pos3 = np.arange(len(sota_methods))
    rng2 = np.random.default_rng(1)
    for xi, method in enumerate(sota_methods):
        times = [r['elapsed_s'] / 60 for r in all_data[method]]
        color = COLORS[method]
        jitter = rng2.uniform(-0.12, 0.12, len(times))
        ax.scatter(xi + jitter, times, color=color, s=55, zorder=4,
                   edgecolors='white', linewidths=0.6)
        m, s = np.mean(times), np.std(times, ddof=1)
        ax.bar(xi, m, width=0.45, color=color, alpha=0.30, zorder=2)
        ax.errorbar(xi, m, yerr=s, fmt='none', color=color,
                    capsize=6, linewidth=2, zorder=5)
        ax.text(xi, 0.5, f'{m:.1f} min', ha='center',
                fontsize=9, color=color, fontweight='bold')

    ax.set_xticks(x_pos3)
    ax.set_xticklabels([METHOD_LABELS[m] for m in sota_methods], fontsize=11)
    ax.set_ylabel('Wall-clock time (min)')
    ax.set_title('Training time per run\n'
                 '(3 tasks total, Intel Arc B580 XPU)', fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Saved: {OUT_PNG}')

    # ── Console summary ───────────────────────────────────────────────────────
    print('\nMetric summary (mean ± std):')
    print(f"{'Method':<22}  {'BWT':>12}  {'F(PV)':>12}  {'F(PD)':>12}  "
          f"{'Avg Acc':>12}  {'Time (min)':>12}")
    print('─' * 82)

    # Sequential baseline
    print(f"{'Naive FT (Sequential)':<22}  "
          f"{_fmt_mean_std(SEQ_STATS['bwt']['mean'],     SEQ_STATS['bwt']['std']):>12}  "
          f"{_fmt_mean_std(SEQ_STATS['f_pv']['mean'],    SEQ_STATS['f_pv']['std']):>12}  "
          f"{_fmt_mean_std(SEQ_STATS['f_pd']['mean'],    SEQ_STATS['f_pd']['std']):>12}  "
          f"{_fmt_mean_std(SEQ_STATS['avg_acc']['mean'], SEQ_STATS['avg_acc']['std']):>12}  "
          f"{'n/a':>10}")

    for method in [m for m in METHODS if m != 'seq']:
        runs  = all_data[method]
        bwts  = [r['bwt'] for r in runs]
        fpv   = [r['forgetting'].get('PlantVillage', 0) for r in runs]
        fpd   = [r['forgetting'].get('PlantDoc', 0)     for r in runs]
        accs  = [r['avg_acc']  for r in runs]
        times = [r['elapsed_s'] / 60 for r in runs]
        print(f"{METHOD_LABELS[method]:<22}  "
              f"{_fmt_mean_std(np.mean(bwts), np.std(bwts, ddof=1)):>12}  "
              f"{_fmt_mean_std(np.mean(fpv),  np.std(fpv,  ddof=1)):>12}  "
              f"{_fmt_mean_std(np.mean(fpd),  np.std(fpd,  ddof=1)):>12}  "
              f"{_fmt_mean_std(np.mean(accs), np.std(accs, ddof=1)):>12}  "
              f"{np.mean(times):.1f} min")


if __name__ == '__main__':
    plot()
