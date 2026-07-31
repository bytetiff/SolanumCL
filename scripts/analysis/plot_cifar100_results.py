"""Plot Seq-CIFAR-100 results from run JSON files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RUNS = ROOT / 'reports' / 'runs'
OUT = ROOT / 'reports' / 'plots' / 'cifar100_results_histogram.png'
OUT_MEMORY = ROOT / 'reports' / 'plots' / 'cifar100_memory_histogram.png'

METHODS = [
    ('Finetuning', 'naiveft_cifar100', '#9E9E9E', 0.0),
    ('GACL', 'gacl_cifar100', '#FF9800', 5.3),
    ('EASE', 'ease_cifar100', '#7E57C2', 15.1),
    ('DER++', 'derpp_cifar100', '#00BCD4', 15.4),
    ('SGFR', 'sgfr_cifar100', '#2196F3', 15.4),
    ('FeCAM', 'fecam_cifar100', '#4CAF50', 235.9),
]


def load_runs(dirname: str) -> list[dict]:
    return [
        json.loads(path.read_text(encoding='utf-8'))
        for path in sorted((RUNS / dirname).glob('run_*_result.json'))
    ]


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def add_value_labels(ax, bars, values, metric: str) -> None:
    y0, y1 = ax.get_ylim()
    span = y1 - y0
    for bar, value in zip(bars, values):
        x = bar.get_x() + bar.get_width() / 2
        if value >= 0:
            y = value + 0.025 * span
            va = 'bottom'
        else:
            y = value - 0.025 * span
            va = 'top'
        suffix = '%' if metric != 'Memory' else ' MB'
        ax.text(
            x, y, f'{value:.2f}{suffix}',
            ha='center', va=va, fontsize=8, rotation=0,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=1.2),
        )


def main() -> None:
    rows = []
    for label, dirname, color, memory_mb in METHODS:
        runs = load_runs(dirname)
        if not runs:
            print(f'[WARN] No runs found: {dirname}')
            continue
        faa = [r['avg_acc'] for r in runs]
        bwt = [r['bwt'] for r in runs]
        fm = [r['avg_forgetting'] for r in runs]
        rows.append({
            'label': label,
            'color': color,
            'memory_mb': memory_mb,
            'faa': mean_std(faa),
            'bwt': mean_std(bwt),
            'fm': mean_std(fm),
        })

    labels = [r['label'] for r in rows]
    colors = [r['color'] for r in rows]
    x = np.arange(len(rows))

    fig, ax = plt.subplots(figsize=(10.8, 4.8), constrained_layout=True)
    fig.suptitle('Seq-CIFAR-100 Results (10 tasks, 100 classes, n=5)', fontsize=13, fontweight='bold')

    metrics = [
        ('FAA', 'faa', '#4CAF50'),
        ('BWT', 'bwt', '#FF9800'),
        ('FM', 'fm', '#2196F3'),
    ]
    width = 0.23
    offsets = [-width, 0.0, width]
    for offset, (metric_label, key, metric_color) in zip(offsets, metrics):
        means = [r[key][0] for r in rows]
        stds = [r[key][1] for r in rows]
        bars = ax.bar(
            x + offset, means, yerr=stds, capsize=3, width=width,
            label=metric_label, color=metric_color,
            edgecolor='#222222', linewidth=0.6,
        )
        add_value_labels(ax, bars, means, metric_label)

    ax.axhline(0, color='#222222', linewidth=0.8)
    ax.set_ylabel('Metric value (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha='right')
    ax.set_ylim(-106, 104)
    ax.grid(axis='y', linestyle='--', alpha=0.32)
    ax.legend(ncol=3, loc='upper center', frameon=False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {OUT}')

    fig, ax = plt.subplots(figsize=(8.6, 4.2), constrained_layout=True)
    memory = [r['memory_mb'] for r in rows]
    bars = ax.bar(
        x, memory, width=0.66, color=colors,
        edgecolor='#222222', linewidth=0.7,
    )
    ax.set_title('Seq-CIFAR-100 Memory Footprint', fontsize=13, fontweight='bold')
    ax.set_ylabel('Memory (MB)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha='right')
    ax.set_ylim(0, max(memory) * 1.18)
    ax.grid(axis='y', linestyle='--', alpha=0.32)
    for bar, value in zip(bars, memory):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(memory) * 0.025,
            f'{value:.1f} MB',
            ha='center',
            va='bottom',
            fontsize=9,
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.82, pad=1.2),
        )
    fig.savefig(OUT_MEMORY, dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {OUT_MEMORY}')


if __name__ == '__main__':
    main()
