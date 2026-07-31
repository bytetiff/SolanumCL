"""
Radar (spider) chart: final accuracy per dataset for each CL method.

Usage:
    python mammoth_integration/plot_radar.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MAMMOTH_DIR = ROOT / 'reports' / 'mammoth'
OUT_PNG = ROOT / 'reports' / 'plots' / 'radar_comparison.png'
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

# ── Data ──────────────────────────────────────────────────────────────────────
# Sequential and Joint Training from aggregate_metrics.txt (10 runs)
BASELINES = {
    'Sequential\n(lower bound)': {
        'means': [93.07, 36.52, 60.46],
        'color': '#E07B54', 'ls': '--', 'lw': 1.8, 'alpha': 0.55,
    },
    'Joint Training\n(upper bound)': {
        'means': [99.65, 84.09, 94.19],
        'color': '#2C7BB6', 'ls': '--', 'lw': 1.8, 'alpha': 0.55,
    },
}

SOTA_COLORS = {
    'ewc':     ('#9B59B6', 'EWC'),
    'lwf':     ('#27AE60', 'LwF'),
    'icarl':   ('#E74C3C', 'iCaRL'),
    'ease':    ('#1ABC9C', 'EASE-ConvNeXt'),
    'inflora': ('#3498DB', 'InfLoRA-ConvNeXt'),
}

TASK_NAMES = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
AXES_LABELS = ['PlantVillage\n(PV)', 'PlantDoc\n(PD)', 'Tomato\nVillage (TV)']


def load_means(method: str):
    path = MAMMOTH_DIR / f'{method}_results.json'
    with open(path, encoding='utf-8') as f:
        runs = json.load(f)
    means = []
    stds  = []
    for name in TASK_NAMES:
        vals = [r['accuracy'][name] for r in runs]
        means.append(np.mean(vals))
        stds.append(np.std(vals, ddof=1))
    return means, stds


def make_radar(ax, values, color, label, ls='-', lw=2.5, alpha=0.85,
               fill_alpha=0.10, marker='o', markersize=6):
    N = len(values)
    angles = [n / N * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    vals = list(values) + [values[0]]

    ax.plot(angles, vals, color=color, linewidth=lw, linestyle=ls,
            label=label, marker=marker, markersize=markersize, alpha=alpha)
    ax.fill(angles, vals, color=color, alpha=fill_alpha)


def plot():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('[ERROR] matplotlib not found')
        sys.exit(1)

    N = 3
    angles = [n / N * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7),
                           subplot_kw=dict(polar=True))

    # ── Grid styling ──────────────────────────────────────────────────────────
    ax.set_facecolor('#f8f9fa')
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 105)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20%', '40%', '60%', '80%', '100%'],
                       fontsize=8, color='#666666')
    ax.yaxis.set_tick_params(pad=6)
    ax.grid(color='#cccccc', linewidth=0.8, linestyle='-', alpha=0.7)
    ax.spines['polar'].set_color('#bbbbbb')

    # Axis labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(AXES_LABELS, fontsize=11, fontweight='bold')

    # ── Baselines ─────────────────────────────────────────────────────────────
    for label, cfg in BASELINES.items():
        make_radar(ax, cfg['means'], cfg['color'], label,
                   ls=cfg['ls'], lw=cfg['lw'], alpha=cfg['alpha'],
                   fill_alpha=0.06, marker='s', markersize=5)

    # ── SOTA methods ──────────────────────────────────────────────────────────
    for method, (color, name) in SOTA_COLORS.items():
        means, stds = load_means(method)

        # Error bars as shaded band
        vals_hi = [min(m + s, 105) for m, s in zip(means, stds)]
        vals_lo = [max(m - s, 0)   for m, s in zip(means, stds)]
        hi = vals_hi + [vals_hi[0]]
        lo = vals_lo + [vals_lo[0]]
        ax.fill_between(angles, lo, hi, color=color, alpha=0.10)

        make_radar(ax, means, color,
                   label=f'{name}  ({means[0]:.1f} / {means[1]:.1f} / {means[2]:.1f}%)',
                   lw=2.5, alpha=0.95, fill_alpha=0.07, markersize=7)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend = ax.legend(
        loc='upper right',
        bbox_to_anchor=(1.42, 1.18),
        fontsize=9.5,
        framealpha=0.9,
        edgecolor='#cccccc',
        title='Method  (PV / PD / TV)',
        title_fontsize=9,
    )

    ax.set_title('Continual Learning: final accuracy per dataset\n'
                 '(mean ± std, 5 runs; shaded band = ±1 std)',
                 fontsize=12, pad=20, y=1.08)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Saved: {OUT_PNG}')


if __name__ == '__main__':
    plot()
