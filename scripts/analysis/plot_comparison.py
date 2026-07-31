"""
Comparison plots for CL methods: SGFR, SGFR-A, GACL, EASE.

Generates:
  1. Bar chart: FAA / BWT / FM side-by-side
  2. Per-task accuracy grouped bar chart
  3. Scatter: FAA vs BWT (efficiency frontier)

Usage:
    python scripts/analysis/plot_comparison.py
    python scripts/analysis/plot_comparison.py --out reports/plots/
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    'font.family':     'DejaVu Sans',
    'font.size':       11,
    'axes.titlesize':  12,
    'axes.labelsize':  11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi':      150,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
})

COLORS = {
    'SGFR':   '#2196F3',   # blue
    'SGFR-A': '#4CAF50',   # green
    'GACL':   '#FF9800',   # orange
    'EASE':   '#E91E63',   # pink/red
}

TASK_NAMES = [
    'Tomato', 'Potato', 'Pepper', 'Apple', 'Grape',
    'Cassava', 'Mango', 'Cashew', 'Coffee', 'Tea',
    'OtherBig', 'Other', 'Maize', 'Sugarcane',
]


# Data loading

def _load_runs(run_dir: Path):
    """Returns list of per-run result dicts."""
    runs = []
    for p in sorted(run_dir.glob('run_*_result.json')):
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def _agg(runs: list, key: str):
    vals = [r[key] for r in runs if key in r]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def _load_all(runs_base: Path) -> dict:
    """Returns {method_name: {'faa', 'bwt', 'fm', 'per_task', 'n_runs'}}"""
    methods = {}

    dirs = {
        'SGFR':   runs_base / 'sgfr_leafnet_psize',
        'SGFR-A': runs_base / 'sgfr_leafnet_psize_adaptK_projG_wReplay',
        'GACL':   runs_base / 'gacl_leafnet_r1.0',
        'EASE':   runs_base / 'ease_leafnet_b64',
    }

    for name, d in dirs.items():
        if not d.exists():
            print(f'  [SKIP] {name}: {d} not found')
            continue
        runs = _load_runs(d)
        if not runs:
            print(f'  [SKIP] {name}: no run JSONs')
            continue

        faa_m, faa_s = _agg(runs, 'avg_acc')
        bwt_m, bwt_s = _agg(runs, 'bwt')

        # FM: avg_forgetting field
        fm_vals = [r['avg_forgetting'] for r in runs if 'avg_forgetting' in r]
        fm_m  = statistics.mean(fm_vals)   if fm_vals else None
        fm_s  = (statistics.stdev(fm_vals) if len(fm_vals) > 1 else 0.0) if fm_vals else None

        # Per-task accuracy
        per_task: dict[str, tuple] = {}
        for t in TASK_NAMES:
            vals = [r['accuracy'].get(t, r['accuracy'].get(t.lower(), None))
                    for r in runs]
            vals = [v for v in vals if v is not None]
            if vals:
                per_task[t] = (
                    statistics.mean(vals),
                    statistics.stdev(vals) if len(vals) > 1 else 0.0,
                )

        methods[name] = {
            'faa':      (faa_m, faa_s),
            'bwt':      (bwt_m, bwt_s),
            'fm':       (fm_m,  fm_s),
            'per_task': per_task,
            'n_runs':   len(runs),
        }
        print(f'  {name}: {len(runs)} runs  FAA={faa_m:.2f}±{faa_s:.2f}  '
              f'BWT={bwt_m:+.2f}  FM={fm_m:.2f}' if fm_m else
              f'  {name}: {len(runs)} runs  FAA={faa_m:.2f}±{faa_s:.2f}  BWT={bwt_m:+.2f}')

    return methods


# Plot 1: FAA / BWT / FM bar chart

def plot_summary_bars(methods: dict, out_path: Path):
    names = list(methods.keys())
    colors = [COLORS.get(n, '#888') for n in names]
    x = np.arange(len(names))
    w = 0.55

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    fig.suptitle('CL Methods Comparison — LeafNet (88 classes, 14 tasks)', fontweight='bold', y=1.01)

    ax = axes[0]
    faa_m = [methods[n]['faa'][0] for n in names]
    faa_s = [methods[n]['faa'][1] for n in names]
    bars = ax.bar(x, faa_m, w, yerr=faa_s, capsize=5, color=colors,
                  edgecolor='white', linewidth=0.5, error_kw={'elinewidth': 1.5})
    ax.set_title('Final Average Accuracy (FAA ↑)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 100)
    ax.axhline(0, color='#ccc', lw=0.8)
    for bar, m, s in zip(bars, faa_m, faa_s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 1.5,
                f'{m:.1f}', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    ax = axes[1]
    bwt_m = [methods[n]['bwt'][0] for n in names]
    bwt_s = [methods[n]['bwt'][1] for n in names]
    bar_colors = [COLORS.get(n, '#888') for n in names]
    bars = ax.bar(x, bwt_m, w, yerr=bwt_s, capsize=5, color=bar_colors,
                  edgecolor='white', linewidth=0.5, error_kw={'elinewidth': 1.5})
    ax.set_title('Backward Transfer (BWT)\n+: positive transfer  −: forgetting')
    ax.set_ylabel('BWT (%)')
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.axhline(0, color='#333', lw=1.2, linestyle='--', alpha=0.5)
    yabs = max(abs(v) for v in bwt_m) + max(bwt_s) + 3
    ax.set_ylim(-yabs, yabs)
    for bar, m, s in zip(bars, bwt_m, bwt_s):
        offset = s + 1.2 if m >= 0 else -(s + 1.2)
        va = 'bottom' if m >= 0 else 'top'
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (s if m >= 0 else -s) + (1.2 if m >= 0 else -1.2),
                f'{m:+.1f}', ha='center', va=va, fontsize=9.5, fontweight='bold')

    ax = axes[2]
    fm_m = [methods[n]['fm'][0] if methods[n]['fm'][0] is not None else 0 for n in names]
    fm_s = [methods[n]['fm'][1] if methods[n]['fm'][1] is not None else 0 for n in names]
    bars = ax.bar(x, fm_m, w, yerr=fm_s, capsize=5, color=colors,
                  edgecolor='white', linewidth=0.5, error_kw={'elinewidth': 1.5})
    ax.set_title('Forgetting Measure (FM ↓)')
    ax.set_ylabel('FM (%)')
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, max(fm_m) + max(fm_s) + 3)
    ax.axhline(0, color='#ccc', lw=0.8)
    for bar, m, s in zip(bars, fm_m, fm_s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.3,
                f'{m:.1f}', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


# Plot 2: Per-task accuracy grouped bar chart

def plot_per_task(methods: dict, out_path: Path):
    names  = list(methods.keys())
    n_m    = len(names)
    n_t    = len(TASK_NAMES)
    x      = np.arange(n_t)
    total_w = 0.75
    w      = total_w / n_m

    fig, ax = plt.subplots(figsize=(16, 5.5))

    for i, name in enumerate(names):
        pt = methods[name]['per_task']
        means = [pt.get(t, (0, 0))[0] for t in TASK_NAMES]
        stds  = [pt.get(t, (0, 0))[1] for t in TASK_NAMES]
        offset = (i - (n_m - 1) / 2) * w
        ax.bar(x + offset, means, w, yerr=stds, capsize=3,
               label=name, color=COLORS.get(name, '#888'),
               edgecolor='white', linewidth=0.3,
               error_kw={'elinewidth': 1.0, 'alpha': 0.7})

    ax.set_title('Per-Task Accuracy — LeafNet CIL (mean ± std)', fontweight='bold')
    ax.set_ylabel('Accuracy (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(TASK_NAMES, rotation=30, ha='right')
    ax.set_ylim(0, 108)
    ax.axhline(0, color='#ccc', lw=0.5)
    ax.legend(loc='upper right', ncol=n_m, framealpha=0.9)

    # Add run count annotation
    run_info = '  '.join(f'{n} (n={methods[n]["n_runs"]})' for n in names)
    ax.text(0.01, 0.99, run_info, transform=ax.transAxes,
            fontsize=8, va='top', color='#555')

    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


# Plot 3: FAA vs BWT scatter (efficiency frontier)

def plot_faa_bwt_scatter(methods: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 5.5))

    for name, d in methods.items():
        faa_m, faa_s = d['faa']
        bwt_m, bwt_s = d['bwt']
        color = COLORS.get(name, '#888')
        ax.errorbar(bwt_m, faa_m,
                    xerr=bwt_s, yerr=faa_s,
                    fmt='o', color=color,
                    markersize=10, capsize=5,
                    elinewidth=1.5, markeredgecolor='white',
                    markeredgewidth=1.5, label=name, zorder=5)
        ax.annotate(name, (bwt_m, faa_m),
                    textcoords='offset points', xytext=(8, 4),
                    fontsize=10, fontweight='bold', color=color)

    ax.axvline(0, color='#333', lw=1.0, linestyle='--', alpha=0.4, label='BWT=0')
    ax.set_xlabel('Backward Transfer (BWT %)  →  right = less forgetting')
    ax.set_ylabel('Final Average Accuracy (FAA %)')
    ax.set_title('FAA vs BWT — LeafNet CIL\n(ideal: top-right)', fontweight='bold')

    # Annotate quadrants
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.text(0.02, 0.02, 'Forgetting', transform=ax.transAxes,
            fontsize=8, color='#bbb', va='bottom')
    ax.text(0.72, 0.02, 'Positive transfer', transform=ax.transAxes,
            fontsize=8, color='#bbb', va='bottom')

    ax.legend(loc='lower right', framealpha=0.9)
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


# Plot 4: Summary table (text figure)

def print_table(methods: dict):
    print()
    print('=' * 72)
    print(f'  {"Method":<10} {"n":>4}  {"FAA":>14}  {"BWT":>14}  {"FM":>12}')
    print('  ' + '-' * 68)
    for name, d in methods.items():
        faa_m, faa_s = d['faa']
        bwt_m, bwt_s = d['bwt']
        fm_m,  fm_s  = d['fm'] if d['fm'][0] is not None else (float('nan'), 0)
        n = d['n_runs']
        print(f'  {name:<10} {n:>4}  '
              f'{faa_m:6.2f} ±{faa_s:5.2f}%  '
              f'{bwt_m:+6.2f} ±{bwt_s:5.2f}%  '
              f'{fm_m:5.2f} ±{fm_s:4.2f}%')
    print('=' * 72)
    print()


# Main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path,
                        default=ROOT / 'reports' / 'plots' / 'comparison')
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_base = ROOT / 'reports' / 'runs'
    print('Loading results...')
    methods = _load_all(runs_base)

    if not methods:
        print('No methods found.')
        return

    print_table(methods)

    print('Generating plots...')
    plot_summary_bars(methods, out_dir / 'summary_bars.png')
    plot_per_task(methods,     out_dir / 'per_task_accuracy.png')
    plot_faa_bwt_scatter(methods, out_dir / 'faa_vs_bwt.png')

    print(f'\nAll plots saved to {out_dir}/')


if __name__ == '__main__':
    main()
