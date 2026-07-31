
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pathlib
import matplotlib.ticker

DATA = {
    'Finetuning': {'b1':   7.09, 'b32': 0.44},
    'GACL':       {'b1':   6.80, 'b32': 0.67},
    'EASE':       {'b1': 175.30, 'b32': 8.71},
    'DER++':      {'b1':   7.64, 'b32': 0.46},
    'SGFR':       {'b1':   7.67, 'b32': 0.47},
    'FeCAM':      {'b1':  14.40, 'b32': 0.89},  # backbone + Mahalanobis NCM (CPU)
    'CODA-P':     {'b1':  29.32, 'b32': 2.80},  # ViT-B/16 prompts, final LeafNet prompt pool
}

METHODS = list(DATA.keys())
BATCHES = ['b1', 'b32']

BATCH_COLORS = {'b1':  '#4878CF', 'b32': '#D65F5F'}
BATCH_EDGES  = {'b1':  '#2A58AF', 'b32': '#A03030'}
BATCH_LABELS = {'b1':  'Batch = 1 (ms/image)', 'b32': 'Batch = 32 (ms/image)'}

W       = 0.28
GAP     = 0.12
GROUP   = len(BATCHES) * W + GAP
x_centers = np.arange(len(METHODS)) * GROUP
offsets   = np.array([-0.5, 0.5]) * W

fig, ax = plt.subplots(figsize=(9.4, 3.6))
fig.subplots_adjust(left=0.10, right=0.98, top=0.97, bottom=0.20)

for batch, offset in zip(BATCHES, offsets):
    xs   = x_centers + offset
    vals = [DATA[m][batch] for m in METHODS]

    ax.bar(xs, vals, width=W,
           color=BATCH_COLORS[batch], edgecolor=BATCH_EDGES[batch],
           linewidth=0.7, zorder=3, label=BATCH_LABELS[batch])

    for xi, v in zip(xs, vals):
        va  = 'bottom'
        lbl = f'{v:.2f}' if v < 10 else f'{v:.1f}'
        ax.text(xi, v * 1.35, lbl,
                ha='center', va=va, fontsize=5.5, fontweight='bold', color='#111111')

ax.set_yscale('log')
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda v, _: f'{v:g}'))
ax.set_xticks(x_centers)
ax.set_xticklabels(METHODS, fontsize=9)
ax.set_ylabel('Latency (ms / image, log scale)', fontsize=9)
ax.tick_params(axis='y', labelsize=8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', linestyle=':', linewidth=0.5, alpha=0.6, zorder=1, which='both')


ax.legend(fontsize=8, frameon=False, loc='upper center', ncol=2,
          bbox_to_anchor=(0.5, -0.13))

out = pathlib.Path('reports/icdm-2026/figs/fig_inference_comparison.png')
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
