
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pathlib

DATA = {
    'Finetuning': {'FAA': (36.07, 0.31),  'BWT': (-25.84, 0.88), 'FM': (25.84, 0.88)},
    'GACL':       {'FAA': (78.73, 4.84),  'BWT': ( -9.47, 3.09), 'FM': ( 9.27, 2.39)},
    'EASE':       {'FAA': (79.63, 1.88),  'BWT': (-10.91, 1.98), 'FM': (10.91, 1.98)},
    'DER++':      {'FAA': (84.47, 0.60),  'BWT': (+19.22, 0.97), 'FM': ( 1.76, 0.34)},
    'SGFR':       {'FAA': (81.65, 0.60),  'BWT': (+42.70, 1.14), 'FM': ( 1.63, 0.30)},
    'FeCAM':      {'FAA': (92.10, 0.33),  'BWT': ( -0.46, 0.08), 'FM': ( 0.46, 0.08)},
}

METHODS = list(DATA.keys())
METRICS = ['FAA', 'BWT', 'FM']

METRIC_COLORS = {'FAA': '#4878CF', 'BWT': '#6ACC65', 'FM': '#D65F5F'}
METRIC_EDGES  = {'FAA': '#2A58AF', 'BWT': '#3A9A35', 'FM': '#A03030'}
METRIC_LABELS = {'FAA': 'FAA (%)', 'BWT': 'BWT (%)', 'FM': 'FM (%)'}

W = 0.20          # single bar width
GAP = 0.10        # gap between groups
GROUP = len(METRICS) * W + GAP
x_centers = np.arange(len(METHODS)) * GROUP
offsets = np.array([-1, 0, 1]) * W
CAP = 2.0

fig, ax = plt.subplots(figsize=(9.6, 3.8))
fig.subplots_adjust(left=0.08, right=0.98, top=0.97, bottom=0.18)

for metric, offset in zip(METRICS, offsets):
    xs    = x_centers + offset
    means = [DATA[m][metric][0] for m in METHODS]
    stds  = [DATA[m][metric][1] for m in METHODS]

    ax.bar(xs, means, width=W,
           color=METRIC_COLORS[metric], edgecolor=METRIC_EDGES[metric],
           linewidth=0.7, zorder=3, label=METRIC_LABELS[metric])

    for xi, mean, std in zip(xs, means, stds):
        if std > 0:
            ax.errorbar(xi, mean, yerr=std, fmt='none',
                        color='#111111', capsize=CAP, linewidth=0.9, capthick=0.9,
                        zorder=4)
        gap = std + 1.6
        sign = 1 if mean >= 0 else -1
        va   = 'bottom' if mean >= 0 else 'top'
        lbl  = f'{mean:+.1f}' if metric == 'BWT' else f'{mean:.1f}'
        ax.text(xi, mean + sign * gap, lbl,
                ha='center', va=va, fontsize=5.0, fontweight='bold', color='#111111')

ax.axhline(0, color='#555555', linewidth=0.8, linestyle='--', zorder=2)
ax.set_xticks(x_centers)
ax.set_xticklabels(METHODS, fontsize=8.5)
ax.set_ylabel('Score (%)', fontsize=9)
ax.tick_params(axis='y', labelsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', linewidth=0.5, alpha=0.6, zorder=1)
ax.set_ylim(-34, 102)
ax.legend(fontsize=8, frameon=False, loc='upper center', ncol=3,
          bbox_to_anchor=(0.5, -0.13))


out = pathlib.Path('reports/icdm-2026/fig_methods_comparison.png')
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
