"""
R-matrix heatmaps for EWC, LwF, iCaRL.

R[i][j] = accuracy on task j evaluated right after training task i.
Mean across 5 runs is shown; per-cell std as annotation.

Usage:
    python mammoth_integration/plot_r_matrix.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MAMMOTH_DIR = ROOT / 'reports' / 'mammoth'
OUT_PNG = ROOT / 'reports' / 'plots' / 'r_matrix_heatmaps.png'
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

TASK_NAMES = ['PlantVillage', 'PlantDoc', 'Tomato\nVillage']
METHODS = ['ewc', 'lwf', 'icarl', 'ease', 'inflora']
METHOD_LABELS = {
    'ewc':     'EWC  (λ=0.4)',
    'lwf':     'LwF  (α=0.5, T=2)',
    'icarl':   'iCaRL  (buffer=500)',
    'ease':    'EASE-ConvNeXt  (bottleneck=64)',
    'inflora': 'InfLoRA-ConvNeXt  (rank=8)',
}


def load_r_matrices(method: str):
    path = MAMMOTH_DIR / f'{method}_results.json'
    with open(path, encoding='utf-8') as f:
        runs = json.load(f)
    matrices = [np.array(r['R_matrix'], dtype=float) for r in runs]
    mean = np.mean(matrices, axis=0)
    std  = np.std(matrices, axis=0, ddof=1)
    return mean, std


def plot():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        print('[ERROR] matplotlib not found')
        sys.exit(1)

    n = len(METHODS)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.2))
    fig.suptitle(
        'R-matrix: accuracy on task j after training task i\n'
        '(mean ± std, 5 runs)',
        fontsize=13, y=1.02
    )

    # White → deep blue colormap
    cmap = LinearSegmentedColormap.from_list(
        'wblue', ['#ffffff', '#1a6faf'], N=256
    )

    for ax, method in zip(axes, METHODS):
        mean, std = load_r_matrices(method)
        T = mean.shape[0]

        im = ax.imshow(mean, vmin=0, vmax=100, cmap=cmap, aspect='equal')

        # Cell annotations: mean\n±std
        for i in range(T):
            for j in range(T):
                m_val = mean[i, j]
                s_val = std[i, j]
                text  = f'{m_val:.1f}\n±{s_val:.1f}'
                # Dark text on light cells, white on dark
                color = 'white' if m_val > 55 else '#1a1a1a'
                ax.text(j, i, text, ha='center', va='center',
                        fontsize=10, color=color, fontweight='bold',
                        linespacing=1.4)

        ax.set_xticks(range(T))
        ax.set_yticks(range(T))
        ax.set_xticklabels(TASK_NAMES, fontsize=9)
        ax.set_yticklabels(TASK_NAMES, fontsize=9)
        ax.set_xlabel('Task evaluated on', fontsize=10)
        ax.set_ylabel('After training task', fontsize=10)
        ax.set_title(METHOD_LABELS[method], fontsize=11, pad=10)

        # Diagonal marker — "just learned" cells
        for k in range(T):
            ax.add_patch(plt.Rectangle(
                (k - 0.5, k - 0.5), 1, 1,
                fill=False, edgecolor='#e67e22', linewidth=2.5
            ))

        # Colorbar per subplot
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Accuracy (%)', fontsize=9)
        cbar.ax.tick_params(labelsize=8)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] Saved: {OUT_PNG}')

    # Print tables to console
    for method in METHODS:
        mean, std = load_r_matrices(method)
        print(f'\n{METHOD_LABELS[method]}')
        header = f"{'After Task':<14}" + ''.join(f"{'Task '+str(j):<18}" for j in range(3))
        print('  ' + header)
        print('  ' + '─' * (14 + 18 * 3))
        for i in range(3):
            row = f"  Task {i:<8}"
            for j in range(3):
                row += f'{mean[i,j]:6.3f} ±{std[i,j]:5.3f}   '
            print(row)


if __name__ == '__main__':
    plot()
