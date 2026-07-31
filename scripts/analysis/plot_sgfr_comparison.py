"""
Comparison figure: SGFR P-Size vs Uniform budget.

Panels:
  A - Inference pipeline schematic (identical for both)
  B - Buffer vector distribution per task
  C - Accuracy + BWT (mean+-std, 10 runs)
  D - Computational cost: training energy vs inference cost

Output: reports/plots/fig_sgfr_comparison.png

Run:
    PYTHONUTF8=1 python scripts/analysis/plot_sgfr_comparison.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

PSIZE_JSON   = ROOT / 'reports' / 'runs' / 'sgfr' / 'sgfr_sgfr_b50_psize_results.json'
UNIFORM_JSON = ROOT / 'reports' / 'runs' / 'sgfr' / 'sgfr_sgfr_b50_uniform_results.json'
INFER_JSON   = ROOT / 'reports' / 'inference_profiling.json'
OUT_PATH     = ROOT / 'reports' / 'plots' / 'fig_sgfr_comparison.png'
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         9,
    'axes.titlesize':    10,
    'axes.labelsize':    9,
    'xtick.labelsize':   8,
    'ytick.labelsize':   8,
    'figure.dpi':        150,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

C_PS  = '#2a7fb8'
C_UN  = '#f28e2b'
C_PV  = '#4e9a6f'   # PlantVillage
C_PD  = '#c0534e'   # PlantDoc
C_TV  = '#7a6bbf'   # TomatoVillage


def load_runs(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def agg(runs, key, subkey=None):
    vals = [r[key] if subkey is None else r[key][subkey] for r in runs]
    return np.mean(vals), np.std(vals, ddof=1)

def load_infer():
    data = json.loads(INFER_JSON.read_text(encoding='utf-8'))
    return {r['method']: r for r in data['results']}


def draw_pipeline(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis('off')
    ax.set_title('(A) Inference Pipeline\n[identical for P-Size and Uniform]',
                 fontsize=10, fontweight='bold', pad=4)

    def box(x, y, w, h, label, sublabel='', color='#dce8f5', fontsize=8.5):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                              boxstyle='round,pad=0.08', linewidth=1.2,
                              edgecolor='#666', facecolor=color, zorder=3)
        ax.add_patch(rect)
        ax.text(x, y + (0.10 if sublabel else 0), label,
                ha='center', va='center', fontsize=fontsize,
                fontweight='bold', zorder=4)
        if sublabel:
            ax.text(x, y - 0.22, sublabel,
                    ha='center', va='center', fontsize=7, color='#555', zorder=4)

    def arrow(x0, x1, y=2.0, color='#444'):
        ax.annotate('', xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle='->', color=color,
                                   lw=1.4, mutation_scale=12), zorder=3)

    y = 2.0
    # Blocks
    box(0.8,  y, 1.2, 0.9, 'Image',      '224×224',    color='#f0f0f0')
    box(2.6,  y, 1.5, 0.9, 'Backbone',   'ConvNeXt-T', color='#dce8f5')
    box(4.55, y, 1.5, 0.9, 'Features',   '768-dim',    color='#dce8f5')
    box(6.6,  y, 1.5, 0.9, 'NCM Lookup', '15 protos',  color='#fff3cc')
    box(8.7,  y, 1.2, 0.9, 'Class',      'argmin dist',color='#e8f5e9')

    # Arrows
    for x0, x1 in [(1.4, 1.85), (3.35, 3.8), (5.3, 5.85), (7.35, 8.1)]:
        arrow(x0, x1, y)

    # Buffer annotation below NCM
    ax.annotate('Buffer\n(750 vectors, 15 classes)',
                xy=(6.6, y - 0.45), xytext=(6.6, 0.5),
                fontsize=7.5, ha='center', color='#8B6914',
                arrowprops=dict(arrowstyle='->', color='#8B6914',
                                lw=1.0, mutation_scale=10),
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#fffbe6',
                          edgecolor='#c9a227', linewidth=0.8))

    # Same cost annotation
    ax.text(5.0, 3.65,
            'Identical inference cost: same backbone, same 15 prototypes',
            ha='center', va='center', fontsize=8, style='italic',
            color='#2e7d32',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#e8f5e9',
                      edgecolor='#66bb6a', linewidth=0.8))


def draw_buffer(ax):
    ax.set_title('(B) Buffer Vectors per Task\n(budget=50, 15 classes, B_total=750)',
                 fontsize=10, fontweight='bold', pad=4)

    # P-Size budgets (computed from log-proportional formula)
    psize_vecs   = {'PlantVillage': 560, 'PlantDoc': 96, 'TomatoVillage': 94}
    uniform_vecs = {'PlantVillage': 500, 'PlantDoc': 150, 'TomatoVillage': 100}

    tasks  = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
    colors = [C_PV, C_PD, C_TV]
    labels = ['PV (10 cls)', 'PD (3 new cls)', 'TV (2 new cls)']

    x      = np.array([0, 1])
    bottom = np.zeros(2)

    for task, color, label in zip(tasks, colors, labels):
        vals = np.array([psize_vecs[task], uniform_vecs[task]], dtype=float)
        bars = ax.bar(x, vals, bottom=bottom, color=color, alpha=0.82,
                      width=0.45, label=label, zorder=3)
        # Annotate inside bar if tall enough
        for xi, v, b in zip(x, vals, bottom):
            if v > 20:
                ax.text(xi, b + v/2, f'{int(v)}',
                        ha='center', va='center', fontsize=8,
                        fontweight='bold', color='white',
                        path_effects=[pe.withStroke(linewidth=1.5,
                                                    foreground='#333')])
        bottom += vals

    # Per-class labels
    for xi, (label_top, n_cls, vecs_dict) in enumerate([
        ('P-Size', [10, 3, 2], psize_vecs),
        ('Uniform', [10, 3, 2], uniform_vecs),
    ]):
        vcls = [list(vecs_dict.values())[i] // n_cls[i] for i in range(3)]
        ax.text(xi, 760, f'{vcls[0]}/cls | {vcls[1]}/cls | {vcls[2]}/cls',
                ha='center', va='bottom', fontsize=7, color='#444')

    ax.set_xticks(x)
    ax.set_xticklabels(['P-Size\n(adaptive)', 'Uniform\n(fixed 50/cls)'])
    ax.set_ylabel('Buffer vectors (total = 750)')
    ax.set_ylim(0, 870)
    ax.axhline(750, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(1.28, 755, '750', fontsize=7.5, color='gray', va='bottom')
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=7.5, framealpha=0.8)


def draw_accuracy(ax, ps_runs, un_runs):
    ax.set_title('(C) Accuracy & BWT\n(mean ± std, 10 runs)',
                 fontsize=10, fontweight='bold', pad=4)

    tasks = ['PlantVillage', 'PlantDoc', 'TomatoVillage', 'Avg', 'BWT']
    labels = ['PV', 'PD', 'TV', 'Avg', 'BWT']

    def get_vals(runs):
        pv  = agg(runs, 'accuracy', 'PlantVillage')
        pd_ = agg(runs, 'accuracy', 'PlantDoc')
        tv  = agg(runs, 'accuracy', 'TomatoVillage')
        avg_m = np.mean([(r['accuracy']['PlantVillage'] +
                          r['accuracy']['PlantDoc'] +
                          r['accuracy']['TomatoVillage']) / 3 for r in runs])
        avg_s = np.std([(r['accuracy']['PlantVillage'] +
                         r['accuracy']['PlantDoc'] +
                         r['accuracy']['TomatoVillage']) / 3 for r in runs], ddof=1)
        bwt = agg(runs, 'bwt')
        return [pv, pd_, tv, (avg_m, avg_s), bwt]

    ps_vals = get_vals(ps_runs)
    un_vals = get_vals(un_runs)

    x   = np.arange(len(tasks))
    w   = 0.32
    bwt_idx = tasks.index('BWT')

    for xi, (ps, un, lbl) in enumerate(zip(ps_vals, un_vals, labels)):
        color_ps = C_PS
        color_un = C_UN

        if xi == bwt_idx:
            # Plot absolute BWT values as negative bars
            b1 = ax.bar(xi - w/2, ps[0], w, yerr=ps[1],
                        color=color_ps, alpha=0.85, capsize=3,
                        error_kw={'linewidth': 1}, zorder=3)
            b2 = ax.bar(xi + w/2, un[0], w, yerr=un[1],
                        color=color_un, alpha=0.85, capsize=3,
                        error_kw={'linewidth': 1}, zorder=3)
            ax.text(xi - w/2, ps[0] - ps[1] - 0.8,
                    f'{ps[0]:+.1f}%', ha='center', va='top', fontsize=7.5)
            ax.text(xi + w/2, un[0] - un[1] - 0.8,
                    f'{un[0]:+.1f}%', ha='center', va='top', fontsize=7.5)
        else:
            ax.bar(xi - w/2, ps[0], w, yerr=ps[1],
                   color=color_ps, alpha=0.85, capsize=3,
                   error_kw={'linewidth': 1}, zorder=3)
            ax.bar(xi + w/2, un[0], w, yerr=un[1],
                   color=color_un, alpha=0.85, capsize=3,
                   error_kw={'linewidth': 1}, zorder=3)
            for val, xpos in [(ps[0], xi - w/2), (un[0], xi + w/2)]:
                ax.text(xpos, val + ps[1] + 0.5, f'{val:.1f}',
                        ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.axhline(0, color='black', linewidth=0.6)
    ax.set_ylabel('Accuracy / BWT (%)')
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    ps_patch = mpatches.Patch(color=C_PS, label='P-Size (adaptive)')
    un_patch = mpatches.Patch(color=C_UN, label='Uniform (fixed 50)')
    ax.legend(handles=[ps_patch, un_patch], fontsize=8, loc='lower right')

    # Delta annotation for BWT
    delta_bwt = agg(ps_runs, 'bwt')[0] - agg(un_runs, 'bwt')[0]
    ax.annotate(f'ΔBWT = {delta_bwt:+.1f}pp',
                xy=(bwt_idx, max(agg(ps_runs, 'bwt')[0], agg(un_runs, 'bwt')[0]) + 1.5),
                ha='center', fontsize=8, color='#c62828',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='#ffebee',
                          edgecolor='#ef9a9a', linewidth=0.8))


def draw_cost(ax, ps_runs, un_runs, infer):
    ax.axis('off')
    ax.set_title('(D) Computational Cost',
                 fontsize=10, fontweight='bold', pad=4)

    sgfr_inf = infer.get('SGFR v2', {})
    e32 = sgfr_inf.get('energy_b32', {})
    e_b1 = sgfr_inf.get('energy_b1', {})
    ms_b1  = sgfr_inf.get('ms_b1', 0)
    ms_b32 = sgfr_inf.get('ms_b32', 0)
    mj_b32 = e32.get('mj_per_image', 0)
    mj_b1  = e_b1.get('mj_per_image', 0)
    pw     = e32.get('mean_power_w', 0)

    ps_ej  = np.mean([r['energy']['energy_j'] for r in ps_runs if 'energy' in r])
    un_ej  = np.mean([r['energy']['energy_j'] for r in un_runs if 'energy' in r])
    ps_t   = np.mean([r['elapsed_s'] for r in ps_runs])
    un_t   = np.mean([r['elapsed_s'] for r in un_runs])

    rows = [
        ('', 'P-Size', 'Uniform', 'Diff'),
        ('─' * 14, '─' * 10, '─' * 10, '─' * 8),
        ('TRAINING', '', '', ''),
        ('  Energy (J)',    f'{ps_ej:.0f}', f'{un_ej:.0f}',
         f'{ps_ej - un_ej:+.0f}'),
        ('  Time (s)',      f'{ps_t:.0f}', f'{un_t:.0f}',
         f'{ps_t - un_t:+.0f}'),
        ('─' * 14, '─' * 10, '─' * 10, '─' * 8),
        ('INFERENCE', '', '', ''),
        ('  ms / b=1',      f'{ms_b1:.2f}', f'{ms_b1:.2f}', '0.00'),
        ('  ms / b=32',     f'{ms_b32:.2f}', f'{ms_b32:.2f}', '0.00'),
        ('  mJ/img b=1*',   f'{mj_b1:.1f}', f'{mj_b1:.1f}', '0.0'),
        ('  mJ/img b=32',   f'{mj_b32:.2f}', f'{mj_b32:.2f}', '0.00'),
        ('  GPU power (W)', f'{pw:.0f}', f'{pw:.0f}', '0'),
        ('  Params (M)',    '27.8', '27.8', '0'),
        ('  Buffer (MB)',   '2.15', '2.15', '0'),
    ]

    col_x = [0.02, 0.40, 0.65, 0.87]
    y0    = 0.95
    dy    = 0.072

    for i, row in enumerate(rows):
        y = y0 - i * dy
        for j, (cell, cx) in enumerate(zip(row, col_x)):
            bold = (i == 0) or (cell.startswith('TRAIN') or cell.startswith('INFER'))
            color = '#333'
            if j == 3 and cell not in ('Diff', '─' * 8, '0.00', '0.0', '0', ''):
                try:
                    v = float(cell.replace('+', ''))
                    color = '#c62828' if v > 0 else ('#2e7d32' if v < 0 else '#333')
                except ValueError:
                    pass
            ax.text(cx, y, cell, transform=ax.transAxes,
                    fontsize=8 if not bold else 8.5,
                    fontweight='bold' if bold else 'normal',
                    va='top', color=color,
                    fontfamily='monospace')

    ax.text(0.02, y0 - len(rows) * dy - 0.02,
            '* b=1 energy derived: power_b32 × latency_b1',
            transform=ax.transAxes, fontsize=7, color='#777', style='italic')

    # Green "same" box for inference
    ax.add_patch(FancyBboxPatch((0.34, 0.09), 0.62, 0.42,
                                transform=ax.transAxes,
                                boxstyle='round,pad=0.01',
                                linewidth=1.2, edgecolor='#66bb6a',
                                facecolor='#f1f8f1', zorder=0, alpha=0.6))
    ax.text(0.95, 0.11, 'Zero inference overhead',
            transform=ax.transAxes, fontsize=7.5, color='#2e7d32',
            style='italic', ha='right', va='bottom')


def main():
    ps_runs  = load_runs(PSIZE_JSON)
    un_runs  = load_runs(UNIFORM_JSON)
    infer    = load_infer()

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle('SGFR: P-Size (Adaptive) vs Uniform Budget\n'
                 'budget=50, 15 classes, B_total=750 vectors',
                 fontsize=13, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.32,
                          left=0.06, right=0.97, top=0.91, bottom=0.05)

    ax_pipe = fig.add_subplot(gs[0, :])   # top row: full width
    ax_buf  = fig.add_subplot(gs[1, 0])
    ax_acc  = fig.add_subplot(gs[1, 1])

    gs2 = gs[1, :].subgridspec(1, 3, wspace=0.35)
    ax_buf  = fig.add_subplot(gs2[0])
    ax_acc  = fig.add_subplot(gs2[1])
    ax_cost = fig.add_subplot(gs2[2])

    draw_pipeline(ax_pipe)
    draw_buffer(ax_buf)
    draw_accuracy(ax_acc, ps_runs, un_runs)
    draw_cost(ax_cost, ps_runs, un_runs, infer)

    fig.savefig(OUT_PATH, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[OK] {OUT_PATH}')


if __name__ == '__main__':
    main()
