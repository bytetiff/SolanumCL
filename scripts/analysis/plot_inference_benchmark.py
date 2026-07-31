"""
Plot inference latency: XPU vs CPU, batch=1 and batch=32.

Reads benchmark_inference.json (XPU) and benchmark_inference_cpu.json (CPU).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 150,
})

COLORS = {
    'SGFR':     '#2196F3',
    'Naive FT': '#9C27B0',
    'GACL':     '#FF9800',
    'EASE':     '#E91E63',
}

REPORTS = ROOT / 'reports'


def load_results() -> dict:
    results = {}
    for path, key in [
        (REPORTS / 'inference_benchmark.json',     'xpu'),
        (REPORTS / 'inference_benchmark_cpu.json', 'cpu'),
    ]:
        if path.exists():
            results[key] = json.load(open(path))['results']
    return results


def plot_grouped(all_results: dict, batch_key: str, batch_label: str, ax):
    """Grouped bar chart: methods on x-axis, XPU/CPU as grouped bars."""
    devices  = list(all_results.keys())         # ['xpu', 'cpu'] or ['xpu']
    methods  = list(next(iter(all_results.values())).keys())
    n_m      = len(methods)
    n_d      = len(devices)
    x        = np.arange(n_m)
    w        = 0.35
    total_w  = w * n_d
    device_colors = {'xpu': '#1565C0', 'cpu': '#E65100'}
    hatches       = {'xpu': '', 'cpu': '///'}

    for i, dev in enumerate(devices):
        data   = all_results[dev]
        vals   = [data[m][batch_key] for m in methods]
        offset = (i - (n_d - 1) / 2) * w
        bars   = ax.bar(
            x + offset, vals, w * 0.92,
            color=[COLORS[m] for m in methods],
            alpha=(0.95 if dev == 'xpu' else 0.55),
            hatch=hatches[dev],
            edgecolor='white', linewidth=0.5,
            label=dev.upper(),
        )
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.05,
                    f'{v:.1f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold',
                    color=device_colors[dev])

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontweight='bold')
    ax.set_title(f'{batch_label}')
    ax.set_ylabel('Latency (ms)')

    if any(all_results[d][m][batch_key] for d in devices for m in methods):
        all_vals = [all_results[d][m][batch_key] for d in devices for m in methods]
        if max(all_vals) / min(all_vals) > 10:
            ax.set_yscale('log')
            ax.set_ylabel('Latency (ms, log scale)')

    ax.legend(loc='upper left', framealpha=0.85, fontsize=9)
    ax.axhline(0, color='#ddd', lw=0.5)


def plot_single_device(data: dict, device_label: str, ax_b1, ax_b32):
    """Simple bar charts when only one device available."""
    methods = list(data.keys())
    colors  = [COLORS[m] for m in methods]
    x = np.arange(len(methods))

    for ax, key, title in [
        (ax_b1,  'ms_b1',  f'Batch=1 (ms/image) — {device_label}'),
        (ax_b32, 'ms_b32', f'Batch=32 (ms/img)  — {device_label}'),
    ]:
        vals = [data[m][key] for m in methods]
        bars = ax.bar(x, vals, 0.55, color=colors, edgecolor='white', linewidth=0.5)
        ax.set_title(title)
        ax.set_ylabel('Latency (ms)')
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontweight='bold')

        if max(vals) / min(vals) > 10:
            ax.set_yscale('log')
            ax.set_ylabel('Latency (ms, log scale)')

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.06,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.axhline(0, color='#ddd', lw=0.5)


def main():
    all_results = load_results()
    if not all_results:
        print('No benchmark JSON found.')
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle('Inference Latency — Intel Arc B580 (XPU) vs CPU',
                 fontweight='bold', y=1.01)

    if len(all_results) >= 2:
        plot_grouped(all_results, 'ms_b1',
                     'Batch = 1  (ms/image, single request)', axes[0])
        plot_grouped(all_results, 'ms_b32',
                     'Batch = 32  (ms/image, throughput)', axes[1])
    else:
        dev   = list(all_results.keys())[0]
        label = dev.upper()
        plot_single_device(all_results[dev], label, axes[0], axes[1])

    fig.tight_layout()
    out = ROOT / 'reports' / 'plots' / 'icdm' / 'fig_inference_benchmark.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), bbox_inches='tight')
    plt.close(fig)
    print(f'Saved -> {out}')

    # Table
    print()
    for dev, data in all_results.items():
        print(f'  [{dev.upper()}]')
        print(f'  {"Method":<12}  {"b1 (ms)":>10}  {"b32 (ms/img)":>14}  {"speedup":>8}')
        print('  ' + '-' * 50)
        for m, r in data.items():
            sp = r['ms_b1'] / r['ms_b32']
            print(f'  {m:<12}  {r["ms_b1"]:>10.2f}  {r["ms_b32"]:>14.3f}  {sp:>7.1f}x')
        print()


if __name__ == '__main__':
    main()
