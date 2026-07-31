
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

INFERENCE_JSON = ROOT / 'reports' / 'inference_profiling.json'
PSIZE_JSON     = ROOT / 'reports' / 'runs' / 'sgfr' / 'sgfr_sgfr_b50_psize_results.json'
UNIFORM_JSON   = ROOT / 'reports' / 'runs' / 'sgfr' / 'sgfr_sgfr_b50_uniform_results.json'
OUT_DIR        = ROOT / 'reports' / 'plots'
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         10,
    'axes.titlesize':    11,
    'axes.labelsize':    10,
    'xtick.labelsize':   9,
    'ytick.labelsize':   9,
    'figure.dpi':        150,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

COLORS = {
    'Naive FT':        '#6c8ebf',
    'EWC':             '#82b366',
    'SGFR v2':         '#d6a04d',
    'EASE (Class-IL)': '#b85c38',
    'InfLoRA':         '#9b59b6',
}
ORDER = ['Naive FT', 'EWC', 'SGFR v2', 'EASE (Class-IL)', 'InfLoRA']
SHORT = {
    'Naive FT':        'Naive FT',
    'EWC':             'EWC',
    'SGFR v2':         'SGFR v2',
    'EASE (Class-IL)': 'EASE',
    'InfLoRA':         'InfLoRA',
}


def load_inference():
    data = json.loads(INFERENCE_JSON.read_text(encoding='utf-8'))
    return {r['method']: r for r in data['results']}


def load_training():
    psize   = json.loads(PSIZE_JSON.read_text(encoding='utf-8'))
    uniform = json.loads(UNIFORM_JSON.read_text(encoding='utf-8'))
    return psize, uniform


def plot_inference_energy(inf: dict, out_path: Path):
    methods = [m for m in ORDER if m in inf]

    has_new = 'energy_b1' in inf[methods[0]]
    if not has_new:
        print('[WARN] energy_b1/energy_b32 не найдены — нужно перезапустить profile_inference.py')
        return

    mj_b1  = [inf[m]['energy_b1']['mj_per_image']   for m in methods]
    mj_b32 = [inf[m]['energy_b32']['mj_per_image']  for m in methods]
    pw_b1  = [inf[m]['energy_b1']['mean_power_w']   for m in methods]
    pw_b32 = [inf[m]['energy_b32']['mean_power_w']  for m in methods]
    short  = [SHORT[m] for m in methods]
    colors = [COLORS[m] for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Inference Energy per Image\n'
                 f'({200} timed iterations, synthetic tensors)',
                 fontsize=12, fontweight='bold')

    for ax, mj_vals, pw_vals, batch_label in [
        (axes[0], mj_b1,  pw_b1,  'Batch = 1'),
        (axes[1], mj_b32, pw_b32, 'Batch = 32'),
    ]:
        x    = np.arange(len(methods))
        bars = ax.bar(x, mj_vals, color=colors, width=0.6, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(short)
        ax.set_ylabel('Energy (mJ / image)')
        ax.set_title(f'Energy per Image — {batch_label}')
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
        ax.set_axisbelow(True)

        for bar, mj, pw in zip(bars, mj_vals, pw_vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(mj_vals) * 0.01,
                    f'{mj:.2f} mJ\n{pw:.0f} W',
                    ha='center', va='bottom', fontsize=8, color='#333333')

        # Baseline reference
        baseline = mj_vals[0]
        ax.axhline(baseline, color='gray', linestyle=':', linewidth=1, alpha=0.6)
        ax.set_ylim(0, max(mj_vals) * 1.22)

        for bar, mj in zip(bars, mj_vals):
            ratio = mj / baseline
            if ratio > 1.05:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() * 0.5,
                        f'×{ratio:.1f}',
                        ha='center', va='center', fontsize=8,
                        color='white', fontweight='bold')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {out_path}')


def plot_training_energy(psize_runs: list, uniform_runs: list, out_path: Path):
    ps_j = [r['energy']['energy_j']     for r in psize_runs   if 'energy' in r]
    un_j = [r['energy']['energy_j']     for r in uniform_runs if 'energy' in r]
    ps_w = [r['energy']['mean_power_w'] for r in psize_runs   if 'energy' in r]
    un_w = [r['energy']['mean_power_w'] for r in uniform_runs if 'energy' in r]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle('SGFR Training Energy: P-Size vs Uniform Budget\n'
                 f'(budget=50, {len(ps_j)} runs each)',
                 fontsize=12, fontweight='bold')

    c_ps = '#d6a04d'
    c_un = '#6c8ebf'
    rng  = np.random.default_rng(42)

    def draw_box(ax, data_ps, data_un, ylabel, title):
        bp = ax.boxplot([data_ps, data_un],
                        labels=['P-Size', 'Uniform'],
                        patch_artist=True,
                        medianprops=dict(color='black', linewidth=2),
                        widths=0.5)
        bp['boxes'][0].set_facecolor(c_ps); bp['boxes'][0].set_alpha(0.75)
        bp['boxes'][1].set_facecolor(c_un); bp['boxes'][1].set_alpha(0.75)
        for patch in bp['whiskers'] + bp['caps']:
            patch.set_linewidth(1)

        for i, (vals, col) in enumerate([(data_ps, '#b07020'), (data_un, '#4a6a9f')], 1):
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(i + jitter, vals, color=col, alpha=0.7, s=30, zorder=4)

        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
        ax.set_axisbelow(True)

        all_vals = data_ps + data_un
        span = max(all_vals) - min(all_vals)
        for i, vals in enumerate([data_ps, data_un], 1):
            ax.text(i, min(all_vals) - span * 0.10,
                    f'μ={np.mean(vals):.0f}\nσ={np.std(vals):.0f}',
                    ha='center', fontsize=8, color='#333333')
        ax.set_ylim(min(all_vals) - span * 0.22, max(all_vals) + span * 0.08)

    draw_box(axes[0], ps_j, un_j, 'Training Energy (J)', 'Total Energy per Run')
    draw_box(axes[1], ps_w, un_w, 'Mean Power (W)',      'Mean GPU Power During Training')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'[OK] {out_path}')


def main():
    inf_data = load_inference()
    psize_runs, uniform_runs = load_training()

    plot_inference_energy(inf_data, OUT_DIR / 'fig_energy_inference.png')
    plot_training_energy(psize_runs, uniform_runs, OUT_DIR / 'fig_energy_training.png')
    print('\nГотово.')


if __name__ == '__main__':
    main()
