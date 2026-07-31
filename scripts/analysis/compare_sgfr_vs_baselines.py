
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT    = Path(__file__).resolve().parent.parent.parent
OUT_PNG = ROOT / 'reports' / 'plots' / 'comparison_sgfr_vs_baselines.png'
OUT_TXT = ROOT / 'reports' / 'comparison_sgfr_vs_baselines.txt'
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

TASK_NAMES = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
LABELS     = ['PlantVillage\n(PV)', 'PlantDoc\n(PD)', 'TomatoVillage\n(TV)']


def load_runs(path: Path) -> list:
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def summarise(runs: list) -> dict:
    result = {}
    for tn in TASK_NAMES:
        vals = [r['accuracy'][tn] for r in runs if tn in r.get('accuracy', {})]
        result[f'acc_{tn}']     = (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    bwts = [r['bwt'] for r in runs if 'bwt' in r]
    result['bwt'] = (np.mean(bwts), np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0)
    result['n']   = len(runs)
    return result


METHODS = {
    'Naive FT': {
        'path':  ROOT / 'reports' / 'mammoth' / 'cil_naive_ft_results.json',
        'color': '#E07B54',
        'hatch': '',
    },
    'EASE\n(Class-IL)': {
        'path':  ROOT / 'reports' / 'mammoth' / 'ease_results.json',
        'color': '#1ABC9C',
        'hatch': '/',
    },
    'SGFR v2\n(ours)': {
        'path':  ROOT / 'reports' / 'runs' / 'sgfr' / 'sgfr_sgfr_b50_results.json',
        'color': '#5B9BD5',
        'hatch': '',
    },
}

data = {}
for name, cfg in METHODS.items():
    runs = load_runs(cfg['path'])
    data[name] = {**summarise(runs), 'color': cfg['color'], 'hatch': cfg['hatch']}
    print(f"[{name.replace(chr(10), ' ')}]  n={data[name]['n']}")
    for tn in TASK_NAMES:
        m, s = data[name][f'acc_{tn}']
        print(f"  {tn:<20}: {m:.2f}% +- {s:.2f}%")
    bm, bs = data[name]['bwt']
    print(f"  {'BWT':<20}: {bm:+.2f}% +- {bs:.2f}%")
    print()


plt.rcParams.update({
    'figure.dpi':         150,
    'font.size':          10,
    'font.family':        'sans-serif',
    'axes.grid':          True,
    'grid.alpha':         0.3,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
})

n_methods = len(data)
n_groups  = len(TASK_NAMES)
x         = np.arange(n_groups)
bar_w     = 0.22
gap       = 0.04

fig, (ax_acc, ax_bwt) = plt.subplots(
    1, 2,
    figsize=(13, 5.5),
    gridspec_kw={'width_ratios': [3, 1]},
)

for i, (name, d) in enumerate(data.items()):
    offset = (i - n_methods / 2 + 0.5) * (bar_w + gap)
    means  = [d[f'acc_{tn}'][0] for tn in TASK_NAMES]
    stds   = [d[f'acc_{tn}'][1] for tn in TASK_NAMES]

    bars = ax_acc.bar(
        x + offset, means, bar_w,
        yerr=stds, capsize=4,
        color=d['color'], alpha=0.88,
        hatch=d['hatch'],
        label=name,
        error_kw=dict(linewidth=1.2, ecolor='#333333'),
        zorder=3,
    )
    for bar, m, s in zip(bars, means, stds):
        ax_acc.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + s + 1.2,
            f'{m:.1f}',
            ha='center', va='bottom', fontsize=8, fontweight='bold',
        )

ax_acc.set_xticks(x)
ax_acc.set_xticklabels(LABELS, fontsize=10)
ax_acc.set_ylabel('Accuracy (%)', fontsize=11)
ax_acc.set_ylim(0, 118)
ax_acc.set_title('Final accuracy per dataset\n(mean ± std)', fontsize=11)
ax_acc.legend(fontsize=9, loc='upper right', framealpha=0.9)

names_short = ['Naive FT', 'EASE', 'SGFR v2']
bwt_means   = [d['bwt'][0] for d in data.values()]
bwt_stds    = [d['bwt'][1] for d in data.values()]
colors      = [d['color']  for d in data.values()]
hatches     = [d['hatch']  for d in data.values()]

bwt_x = np.arange(n_methods)
for i, (m, s, c, h) in enumerate(zip(bwt_means, bwt_stds, colors, hatches)):
    ax_bwt.bar(
        i, m, 0.5,
        yerr=s, capsize=4,
        color=c, alpha=0.88, hatch=h,
        error_kw=dict(linewidth=1.2, ecolor='#333333'),
        zorder=3,
    )
    ax_bwt.text(
        i, m - s - 1.5 if m < 0 else m + s + 0.5,
        f'{m:+.1f}%',
        ha='center', va='top' if m < 0 else 'bottom',
        fontsize=8, fontweight='bold',
    )

ax_bwt.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax_bwt.set_xticks(bwt_x)
ax_bwt.set_xticklabels(names_short, fontsize=9)
ax_bwt.set_ylabel('BWT (%)', fontsize=11)
ax_bwt.set_title('Backward Transfer\n(higher = less forgetting)', fontsize=11)

fig.suptitle(
    'Continual Learning Comparison: Naive FT vs EASE (Class-IL) vs SGFR v2',
    fontsize=12, fontweight='bold', y=1.01,
)

fig.tight_layout()
fig.savefig(OUT_PNG, bbox_inches='tight')
plt.close(fig)
print(f"[OK] Plot saved: {OUT_PNG}")


sep = '=' * 80
lines = [
    sep,
    '  Comparison: Naive FT / EASE (Class-IL) / SGFR v2',
    '  Metric: final accuracy after all tasks (mean +- std)',
    sep,
    f"  {'Method':<22} {'PV':<20} {'PD':<20} {'TV':<20} {'BWT':<12} {'n'}",
    '  ' + '-' * 78,
]

for name, d in data.items():
    n    = d['n']
    short = name.replace('\n', ' ')
    pv   = '{:.2f}% +- {:.2f}%'.format(*d['acc_PlantVillage'])
    pd_  = '{:.2f}% +- {:.2f}%'.format(*d['acc_PlantDoc'])
    tv   = '{:.2f}% +- {:.2f}%'.format(*d['acc_TomatoVillage'])
    bwt  = '{:+.2f}% +- {:.2f}%'.format(*d['bwt'])
    lines.append(f"  {short:<22} {pv:<20} {pd_:<20} {tv:<20} {bwt:<12} {n}")

lines += ['  ' + '-' * 78, sep]
table = '\n'.join(lines)
print(table)

with open(OUT_TXT, 'w', encoding='utf-8') as f:
    f.write(table + '\n')
print(f"[OK] Table saved: {OUT_TXT}")
