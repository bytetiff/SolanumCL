
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent

TASK_NAMES = [
    'Tomato', 'Potato', 'Pepper', 'Apple', 'Grape',
    'Cassava', 'Mango', 'Cashew', 'Coffee', 'Tea',
    'OtherBig', 'Other', 'Maize', 'Sugarcane',
]

METHODS = {
    'Finetuning': 'naiveft_leafnet_e10_imgnet',
    'GACL':       'gacl_leafnet_r1.0_imgnet',
    'EASE':       'ease_leafnet_b64_imgnet',
    'DER++':      'derpp_leafnet_imgnet',
    'SGFR':       'sgfr_leafnet_psize_imgnet_ae5000',
    'FeCAM':      'fecam_leafnet_imgnet',
}

def load_mean_r(run_dir):
    runs = sorted(pathlib.Path(run_dir).glob('run_*_result.json'))
    mats = []
    for r in runs:
        data = json.loads(r.read_text())
        if 'R_matrix' in data and data['R_matrix']:
            mat = np.array([[v if v is not None else np.nan for v in row]
                            for row in data['R_matrix']], dtype=float)
            mats.append(mat)
    if not mats:
        return None
    return np.nanmean(np.stack(mats), axis=0)

fig, axes = plt.subplots(2, 3, figsize=(14.4, 8.5))
fig.subplots_adjust(left=0.06, right=0.93, top=0.94, bottom=0.10,
                    wspace=0.08, hspace=0.32)

T = 14
method_items = list(METHODS.items())
for idx, (name, dname) in enumerate(method_items):
    ax = axes[idx // 3][idx % 3]
    R = load_mean_r(ROOT / 'reports' / 'runs' / dname)

    if R is None:
        # ax.set_title(f'{name}\n(no data)', fontsize=10, fontweight='bold', pad=5)
        ax.axis('off')
        continue

    # Mask lower triangle (task i not yet trained at time j)
    R_plot = R.copy()
    for i in range(T):
        for j in range(i):
            R_plot[i, j] = np.nan

    im = ax.imshow(R_plot, cmap='RdYlGn', vmin=0, vmax=100,
                   aspect='equal', interpolation='nearest')

    # Diagonal border
    for i in range(T):
        ax.add_patch(plt.Rectangle(
            (i - 0.5, i - 0.5), 1, 1,
            fill=False, edgecolor='#222222', linewidth=1.0, zorder=3))

    # Cell values (only non-nan)
    for i in range(T):
        for j in range(i, T):
            v = R_plot[i, j]
            if not np.isnan(v):
                color = 'white' if v < 35 or v > 80 else '#111111'
                ax.text(j, i, f'{v:.0f}',
                        ha='center', va='center',
                        fontsize=4.5, color=color)

    n_runs = len(list((ROOT / 'reports' / 'runs' / dname).glob('run_*_result.json')))
    ax.text(0.5, 1.01, f'{name}  (n={n_runs})',
            transform=ax.transAxes, fontsize=9.5, fontweight='bold',
            ha='center', va='bottom')
    ax.set_xticks(range(T))
    ax.set_yticks(range(T))

    show_ylabels = (idx % 3 == 0)
    ax.set_xticklabels(TASK_NAMES, rotation=45, ha='right', fontsize=6.0)
    ax.set_yticklabels(TASK_NAMES if show_ylabels else [], fontsize=6.0)

for ax in axes.flat[len(method_items):]:
    ax.axis('off')

axes[0][0].set_ylabel('Task evaluated  (row)', fontsize=8)
axes[1][0].set_ylabel('Task evaluated  (row)', fontsize=8)
fig.text(0.5, 0.02, 'Measured after training task  (column)', ha='center', fontsize=8)

# Shared colorbar
cbar_ax = fig.add_axes([0.94, 0.10, 0.012, 0.82])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Accuracy (%)', fontsize=8)
cbar.ax.tick_params(labelsize=7)

out = ROOT / 'reports/icdm-2026/fig_r_matrix.png'
fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
