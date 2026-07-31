
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT    = Path(__file__).resolve().parent.parent.parent
OUTDIR  = ROOT / 'reports' / 'plots'
OUTDIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))


TASK_NAMES = ['PlantVillage', 'PlantDoc', 'TomatoVillage']

def load_summary(path: Path) -> dict:
    runs = json.load(open(path, encoding='utf-8'))
    out  = {}
    for tn in TASK_NAMES:
        vals = [r['accuracy'][tn] for r in runs if tn in r.get('accuracy', {})]
        out[f'acc_{tn}'] = (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    bwts = [r['bwt'] for r in runs]
    avgs = [r['avg_acc'] for r in runs]
    out['bwt']     = (np.mean(bwts), np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0)
    out['avg_acc'] = (np.mean(avgs), np.std(avgs, ddof=1) if len(avgs) > 1 else 0.0)
    return out

acc_data = {
    'Naive FT': load_summary(ROOT / 'reports/mammoth/cil_naive_ft_results.json'),
    'EASE':     load_summary(ROOT / 'reports/mammoth/ease_results.json'),
    'SGFR v2':  load_summary(ROOT / 'reports/runs/sgfr/sgfr_sgfr_b50_results.json'),
}


INFERENCE = {
    'Naive FT': dict(ms_b32=21.40, std_b32=0.06, peak_mb=297.9,
                     n_total=27_831_663, n_train=27_831_663, extra_mb=0.0),
    'EASE':     dict(ms_b32=76.61, std_b32=1.68, peak_mb=412.3,
                     n_total=27_831_663, n_train=27_831_663, extra_mb=8.64),
    'SGFR v2':  dict(ms_b32=21.46, std_b32=0.06, peak_mb=352.0,
                     n_total=27_831_663, n_train=11_535,     extra_mb=2.15),
}

COLORS  = {'Naive FT': '#E07B54', 'EASE': '#1ABC9C', 'SGFR v2': '#5B9BD5'}
METHODS = list(COLORS.keys())

RC = {
    'figure.dpi':        150,
    'font.size':         11,
    'font.family':       'sans-serif',
    'axes.grid':         True,
    'grid.alpha':        0.25,
    'axes.spines.top':   False,
    'axes.spines.right': False,
}


# 1. Accuracy bars

def plot_accuracy_bars():
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    fig.subplots_adjust(left=0.10, right=0.72, top=0.88, bottom=0.12)

    METRICS = ['PlantVillage', 'PlantDoc', 'TomatoVillage', 'BWT']
    MLABELS = ['PlantVillage\n(PV)', 'PlantDoc\n(PD)', 'TomatoVillage\n(TV)', 'BWT']
    x     = np.arange(len(METRICS))
    bar_w = 0.22
    gap   = 0.03

    for i, method in enumerate(METHODS):
        d      = acc_data[method]
        offset = (i - len(METHODS) / 2 + 0.5) * (bar_w + gap)
        means  = [d['bwt'][0] if m == 'BWT' else d[f'acc_{m}'][0] for m in METRICS]
        stds   = [d['bwt'][1] if m == 'BWT' else d[f'acc_{m}'][1] for m in METRICS]

        bars = ax.bar(
            x + offset, means, bar_w,
            yerr=stds, capsize=4,
            color=COLORS[method], alpha=0.88,
            label=method,
            error_kw=dict(linewidth=1.2, ecolor='#333'),
            zorder=3,
        )
        for bar, mv, sv in zip(bars, means, stds):
            ypos = (bar.get_height() + sv + 1.2) if mv >= 0 else (bar.get_height() - sv - 4.5)
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    f'{mv:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.axhline(0, color='#888', linewidth=0.9, linestyle='--', zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(MLABELS, fontsize=10)
    ax.set_ylabel('Accuracy / BWT (%)', labelpad=8)
    ax.set_ylim(-25, 118)
    ax.set_title('Per-Dataset Accuracy & BWT\n(Class-IL, mean ± std)', fontweight='bold')

    ax.legend(
        loc='upper left', bbox_to_anchor=(1.02, 1.0),
        fontsize=10, framealpha=0.85, borderpad=0.8,
        title='Метод', title_fontsize=10,
    )

    out = OUTDIR / 'plot_01_accuracy_bars.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {out}')


INFER_IMG = {
    'Naive FT': dict(ms=6.78,  std=0.60),
    'EASE':     dict(ms=37.49, std=2.83),
    'SGFR v2':  dict(ms=7.05,  std=0.71),
}

MARKERS = {'Naive FT': 's', 'EASE': '^', 'SGFR v2': 'o'}

def plot_accuracy_latency():
    pub_rc = {**RC,
              'figure.dpi':  300,
              'font.size':   12,
              'axes.labelsize': 13,
              'xtick.labelsize': 11,
              'ytick.labelsize': 11,
              'legend.fontsize': 11,
    }
    plt.rcParams.update(pub_rc)

    fig, (ax_sc, ax_bar) = plt.subplots(
        1, 2, figsize=(10, 4.8),
        gridspec_kw={'width_ratios': [1.6, 1]},
    )
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.15, wspace=0.38)

    for method in METHODS:
        avg_m, avg_s = acc_data[method]['avg_acc']
        ms    = INFER_IMG[method]['ms']
        ms_s  = INFER_IMG[method]['std']

        ax_sc.errorbar(
            ms, avg_m, xerr=ms_s, yerr=avg_s,
            fmt=MARKERS[method],
            color=COLORS[method],
            markersize=10, markeredgecolor='white', markeredgewidth=1.2,
            capsize=4, capthick=1.2, elinewidth=1.2,
            label=method, zorder=4,
        )

    pareto_x = [INFER_IMG['Naive FT']['ms'], INFER_IMG['SGFR v2']['ms']]
    pareto_y = [acc_data['Naive FT']['avg_acc'][0], acc_data['SGFR v2']['avg_acc'][0]]
    ax_sc.plot(pareto_x, pareto_y, color='#999', linewidth=1.0,
               linestyle='--', zorder=2, label='Pareto frontier')

    ax_sc.set_xlabel('Inference latency (ms / image)', labelpad=6)
    ax_sc.set_ylabel('Average Accuracy (%) over PV, PD, TV', labelpad=6)
    ax_sc.set_xlim(-1, 45)
    ax_sc.set_ylim(59, 75)
    ax_sc.legend(loc='lower right', framealpha=0.9,
                 edgecolor='#ccc', borderpad=0.9)

    ys    = np.arange(len(METHODS))
    vals  = [INFER_IMG[m]['ms']  for m in METHODS]
    errs  = [INFER_IMG[m]['std'] for m in METHODS]
    cols  = [COLORS[m] for m in METHODS]

    ax_bar.barh(ys, vals, xerr=errs, height=0.45,
                color=cols, alpha=0.85,
                capsize=4, error_kw=dict(elinewidth=1.2, ecolor='#333'),
                zorder=3)

    for yi, (v, e) in enumerate(zip(vals, errs)):
        ax_bar.text(v + e + 0.5, yi, f'{v:.1f} ± {e:.2f}',
                    va='center', fontsize=10)

    ax_bar.set_yticks(ys)
    ax_bar.set_yticklabels(METHODS, fontsize=11)
    ax_bar.set_xlabel('Latency (ms / image)', labelpad=6)
    ax_bar.set_xlim(0, 55)
    ax_bar.invert_yaxis()
    ax_bar.axvline(0, color='#aaa', linewidth=0.6)

    fig.suptitle(
        'Accuracy–Latency Trade-off  (Class-IL · ConvNeXt-Tiny · Intel Arc B580)',
        fontsize=12, fontweight='bold', y=0.97,
    )

    out = OUTDIR / 'plot_02_accuracy_latency.png'
    fig.savefig(out, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'[OK] {out}')


def plot_memory_params():
    pub_rc = {**RC,
              'figure.dpi':     300,
              'font.size':      12,
              'axes.labelsize': 13,
              'xtick.labelsize':11,
              'ytick.labelsize':12,
    }
    plt.rcParams.update(pub_rc)

    fig, (ax_mem, ax_par) = plt.subplots(
        2, 1, figsize=(8, 7),
        gridspec_kw={'hspace': 0.55},
    )
    fig.subplots_adjust(left=0.18, right=0.96, top=0.93, bottom=0.08)

    bar_h = 0.42
    y     = np.arange(len(METHODS))

    model_mbs   = [INFERENCE[m]['n_total'] * 4 / 1024**2 for m in METHODS]
    extra_mbs   = [INFERENCE[m]['extra_mb'] for m in METHODS]
    extra_annot = {
        'Naive FT': '',
        'EASE':     '+8.6 MB (adapters)',
        'SGFR v2':  '+2.2 MB (buffer)',
    }

    ax_mem.barh(y, model_mbs, bar_h,
                color=[COLORS[m] for m in METHODS], alpha=0.55,
                label='Model weights (float32)', zorder=3)
    ax_mem.barh(y, extra_mbs, bar_h, left=model_mbs,
                color=[COLORS[m] for m in METHODS], alpha=0.95,
                hatch='//', label='Extra memory', zorder=3)

    for yi, (mm, em, method) in enumerate(zip(model_mbs, extra_mbs, METHODS)):
        total = mm + em
        ann   = extra_annot[method]
        label = f'{total:.1f} MB  {ann}' if ann else f'{total:.1f} MB'
        ax_mem.text(total + 1.0, yi, label,
                    va='center', ha='left', fontsize=10)

    ax_mem.set_yticks(y)
    ax_mem.set_yticklabels(METHODS, fontsize=12)
    ax_mem.set_xlabel('Memory (MB, float32 weights)', labelpad=6)
    ax_mem.set_xlim(0, 160)
    ax_mem.set_title('(a) Model Memory Footprint', fontweight='bold', loc='left')
    ax_mem.legend(loc='lower right', fontsize=10, framealpha=0.9,
                  edgecolor='#ccc')
    ax_mem.invert_yaxis()

    train_vals = [INFERENCE[m]['n_train'] for m in METHODS]
    total_val  = INFERENCE['Naive FT']['n_total']

    ax_par.barh(y, [total_val] * len(METHODS), bar_h,
                color='#ddd', zorder=2, label=f'Total params ({total_val/1e6:.1f}M)')

    ax_par.barh(y, train_vals, bar_h,
                color=[COLORS[m] for m in METHODS], alpha=0.88,
                zorder=3, label='Trainable params')

    for yi, (tv, method) in enumerate(zip(train_vals, METHODS)):
        pct = tv / total_val * 100
        if tv < 1e6:
            label = f'{tv/1e3:.1f}K  ({pct:.2f}%)'
        else:
            label = f'{tv/1e6:.1f}M  ({pct:.0f}%)'
        ax_par.text(tv * 1.8, yi, label, va='center', ha='left', fontsize=10)

    ax_par.set_xscale('log')
    ax_par.set_xlim(1e3, 5e8)
    ax_par.set_yticks(y)
    ax_par.set_yticklabels(METHODS, fontsize=12)
    ax_par.set_xlabel('Number of parameters (log scale)', labelpad=6)
    ax_par.set_title('(b) Trainable vs. Total Parameters', fontweight='bold', loc='left')
    ax_par.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(
            lambda v, _: f'{v/1e6:.0f}M' if v >= 1e6 else f'{v/1e3:.0f}K'
        )
    )
    ax_par.legend(loc='lower right', fontsize=10, framealpha=0.9,
                  edgecolor='#ccc')
    ax_par.invert_yaxis()

    out = OUTDIR / 'plot_03_memory_params.png'
    fig.savefig(out, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f'[OK] {out}')


import matplotlib.ticker

plot_accuracy_bars()
plot_accuracy_latency()
plot_memory_params()
