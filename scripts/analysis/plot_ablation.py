
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


BASELINE_VALUES: Dict[str, object] = {
    'k_star':        5,
    'replay_ratio':  0.3,
    'lambda_replay': 2.0,
    'budget':        50,
    'strategy':      'sgfr',
    'psize':         True,
}

LOG_SCALE_PARAMS = {'k_star', 'budget'}

PARAM_LABELS: Dict[str, str] = {
    'k_star':        'Subspace rank k*',
    'replay_ratio':  'Replay ratio',
    'lambda_replay': 'Replay loss weight λ',
    'budget':        'Exemplars per class',
    'strategy':      'Buffer strategy',
    'psize':         'P-Size budget',
}

METRIC_LABELS: Dict[str, str] = {
    'avg_acc':       'Avg Accuracy (%)',
    'bwt':           'BWT (%)',
    'avg_forgetting': 'Avg Forgetting (%)',
}


def load_ablation_summary(ablation_dir: Path, param: str) -> Optional[dict]:
    p = ablation_dir / f'ablation_{param}_summary.json'
    if not p.exists():
        print(f'[WARN] Not found: {p}')
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


# Sensitivity curves

def plot_sensitivity_curve(
    summary:        dict,
    param_name:     str,
    metric:         str = 'avg_acc',
    ax:             plt.Axes = None,
    show_secondary: bool = True,
) -> plt.Axes:
    values_dict: Dict[str, dict] = summary.get('values', {})
    if not values_dict:
        return ax

    def _parse_key(k: str):
        try:
            return float(k)
        except ValueError:
            if k.lower() == 'true':
                return True
            if k.lower() == 'false':
                return False
            return k

    items = sorted(values_dict.items(), key=lambda kv: (
        float(kv[0]) if kv[0].replace('.', '', 1).lstrip('-').isdigit() else str(kv[0])
    ))

    xs      = [_parse_key(k) for k, _ in items]
    means   = [v[metric]['mean'] for _, v in items]
    stds    = [v[metric]['std']  for _, v in items]

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    use_log = param_name in LOG_SCALE_PARAMS and all(isinstance(x, (int, float)) for x in xs)
    x_nums = [float(x) for x in xs] if all(isinstance(x, (int, float)) for x in xs) else list(range(len(xs)))

    ax.plot(x_nums, means, 'o-', color='steelblue', linewidth=2, markersize=6, label=metric)
    ax.fill_between(
        x_nums,
        [m - s for m, s in zip(means, stds)],
        [m + s for m, s in zip(means, stds)],
        alpha=0.2, color='steelblue',
    )

    baseline_val = BASELINE_VALUES.get(param_name)
    if baseline_val is not None and baseline_val in xs:
        bl_idx = xs.index(baseline_val)
        bl_x   = x_nums[bl_idx]
        bl_y   = means[bl_idx]
        ax.axvline(bl_x, color='gray', linestyle='--', linewidth=1.2, alpha=0.7, label='baseline')
        ax.axhline(bl_y, color='gray', linestyle=':',  linewidth=1.0, alpha=0.5)

    ax2 = None
    if show_secondary and metric == 'avg_acc':
        bwt_means = [v['bwt']['mean'] for _, v in items]
        ax2 = ax.twinx()
        ax2.plot(x_nums, bwt_means, 's--', color='tomato', linewidth=1.5,
                 markersize=5, alpha=0.7, label='BWT')
        ax2.set_ylabel('BWT (%)', color='tomato', fontsize=9)
        ax2.tick_params(axis='y', labelcolor='tomato', labelsize=8)

    if use_log:
        ax.set_xscale('log')
    ax.set_xticks(x_nums)
    ax.set_xticklabels([str(x) for x in xs], fontsize=9)

    ax.set_xlabel(PARAM_LABELS.get(param_name, param_name), fontsize=10)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=10)
    ax.set_title(f'Sensitivity: {PARAM_LABELS.get(param_name, param_name)}', fontsize=11)
    ax.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles += h2
        labels  += l2
    ax.legend(handles, labels, fontsize=8)

    return ax


def plot_sensitivity_grid(
    ablation_dir: Path,
    params:       List[str],
    out_path:     Path,
    metric:       str = 'avg_acc',
    dpi:          int = 200,
) -> None:
    n = len(params)
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4.5 * nrows))
    axes_flat = np.array(axes).flatten() if n > 1 else [axes]

    for i, param in enumerate(params):
        summary = load_ablation_summary(ablation_dir, param)
        if summary:
            plot_sensitivity_curve(summary, param, metric, ax=axes_flat[i])

    for j in range(len(params), len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle('SGFR Hyperparameter Sensitivity', fontsize=14, y=1.01)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out_path}')


# Strategy comparison bar chart

def plot_strategy_comparison(
    ablation_dir: Path,
    out_path:     Path,
    metrics:      List[str] = None,
    dpi:          int = 200,
) -> None:
    if metrics is None:
        metrics = ['avg_acc', 'bwt', 'avg_forgetting']

    summary = load_ablation_summary(ablation_dir, 'strategy')
    if not summary:
        return

    _all = list(summary.get('values', {}).keys())
    baseline_strat = 'sgfr'
    strategies = [baseline_strat] + [s for s in _all if s != baseline_strat]
    _display = {'sgfr': 'SGFR (ours)', 'kcenter': 'k-Center', 'random': 'Random'}
    strategy_labels = [_display.get(s, s) for s in strategies]
    _palette = ['steelblue', 'darkorange', 'gray', 'purple', 'green']
    colors = _palette[:len(strategies)]

    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 4))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        vals = summary.get('values', {})
        means, stds = [], []
        for strat in strategies:
            v = vals.get(strat, {}).get(metric, {})
            means.append(v.get('mean', 0.0))
            stds.append(v.get('std', 0.0))

        y_pos = np.arange(len(strategies))
        bars = ax.barh(
            y_pos, means, xerr=stds,
            color=colors, alpha=0.85, height=0.5,
            error_kw={'capsize': 4, 'elinewidth': 1.5},
        )

        for bar, mean, std in zip(bars, means, stds):
            ax.text(
                mean + max(stds) * 0.05 + 0.2,
                bar.get_y() + bar.get_height() / 2,
                f'{mean:.2f}±{std:.2f}',
                va='center', fontsize=9,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(strategy_labels, fontsize=10)
        ax.set_xlabel(METRIC_LABELS.get(metric, metric), fontsize=10)
        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=11)
        ax.grid(True, axis='x', alpha=0.3)

        bars[0].set_edgecolor('navy')

    fig.suptitle('SGFR Buffer Strategy Comparison\n(mean ± std, 3 runs)', fontsize=13)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out_path}')


# Confusion matrix

def plot_confusion_from_npy(
    npy_path:    Path,
    task_name:   str,
    class_names: Optional[List[str]] = None,
    out_path:    Path = None,
    normalize:   bool = True,
    cmap:        str  = 'Blues',
    dpi:         int  = 200,
    figsize:     Optional[Tuple[int, int]] = None,
) -> None:
    cm = np.load(str(npy_path))
    n  = cm.shape[0]

    if class_names is None:
        class_names = [str(i) for i in range(n)]

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(cm.astype(float), row_sums,
                            out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        fmt, vmax = '.2f', 1.0
    else:
        cm_plot = cm.astype(float)
        fmt, vmax = 'd', None

    if figsize is None:
        figsize = (max(8, n), max(7, n - 1))

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_plot, annot=True, fmt=fmt, cmap=cmap,
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.4, linecolor='lightgray',
        ax=ax, cbar_kws={'shrink': 0.8},
        vmin=0, vmax=vmax,
    )
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_title(f'SGFR — {task_name} Confusion Matrix'
                 + (' (row-normalized)' if normalize else ''), fontsize=13)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    if out_path is None:
        out_path = npy_path.with_suffix('.png')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out_path}')


# CLI

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Ablation study plots for SGFR',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_sens = sub.add_parser('sensitivity', help='Hyperparameter sensitivity curves')
    p_sens.add_argument(
        '--ablation-dir', type=Path,
        default=ROOT / 'reports' / 'ablation',
    )
    p_sens.add_argument(
        '--params', nargs='+',
        default=['k_star', 'replay_ratio', 'lambda_replay', 'budget'],
        help='Parameters to plot',
    )
    p_sens.add_argument('--metric', default='avg_acc',
                        choices=['avg_acc', 'bwt', 'avg_forgetting'])
    p_sens.add_argument(
        '--out', type=Path,
        default=ROOT / 'reports' / 'ablation' / 'plots' / 'sensitivity_grid.png',
    )
    p_sens.add_argument('--dpi', type=int, default=200)

    p_strat = sub.add_parser('strategy', help='Buffer strategy comparison chart')
    p_strat.add_argument(
        '--ablation-dir', type=Path,
        default=ROOT / 'reports' / 'ablation',
    )
    p_strat.add_argument(
        '--out', type=Path,
        default=ROOT / 'reports' / 'ablation' / 'plots' / 'strategy_comparison.png',
    )
    p_strat.add_argument('--dpi', type=int, default=200)

    p_cm = sub.add_parser('confusion', help='Confusion matrix from .npy file')
    p_cm.add_argument('--npy', type=Path, required=True,
                      help='Path to .npy confusion matrix file')
    p_cm.add_argument('--task-name', default='Task', help='Task name for title')
    p_cm.add_argument('--class-names', nargs='+', default=None,
                      help='Class names (space-separated)')
    p_cm.add_argument('--out', type=Path, default=None,
                      help='Output PNG path (default: same dir as .npy)')
    p_cm.add_argument('--no-normalize', action='store_true',
                      help='Plot raw counts instead of row-normalized recall')
    p_cm.add_argument('--dpi', type=int, default=200)

    return parser.parse_args()


def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    args = _parse_args()

    if args.command == 'sensitivity':
        plot_sensitivity_grid(
            ablation_dir = args.ablation_dir,
            params       = args.params,
            out_path     = args.out,
            metric       = args.metric,
            dpi          = args.dpi,
        )

    elif args.command == 'strategy':
        plot_strategy_comparison(
            ablation_dir = args.ablation_dir,
            out_path     = args.out,
            dpi          = args.dpi,
        )

    elif args.command == 'confusion':
        plot_confusion_from_npy(
            npy_path    = args.npy,
            task_name   = args.task_name,
            class_names = args.class_names,
            out_path    = args.out,
            normalize   = not args.no_normalize,
            dpi         = args.dpi,
        )


if __name__ == '__main__':
    main()
