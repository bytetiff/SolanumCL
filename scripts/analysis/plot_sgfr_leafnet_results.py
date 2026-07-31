
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

plt.rcParams.update({
    'font.size': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
})

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_PATH = ROOT / 'reports' / 'runs' / 'sgfr_leafnet_psize' / 'sgfr_leafnet_psize_results.json'
OUTPUT_DIR   = ROOT / 'reports' / 'plots'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    with open(RESULTS_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get('all_results', [])


def plot_per_task_accuracy(results):
    task_names = results[0]['task_names']
    acc_per_task = {t: [] for t in task_names}
    for run in results:
        for t in task_names:
            acc_per_task[t].append(run['accuracy'].get(t, 0.0))

    means = [np.mean(acc_per_task[t]) for t in task_names]
    stds  = [np.std(acc_per_task[t], ddof=1) for t in task_names]

    fig, ax = plt.subplots(figsize=(16, 8))
    x = np.arange(len(task_names))
    bars = ax.bar(x, means, yerr=stds, capsize=5,
                  color=plt.cm.viridis(np.linspace(0.2, 0.8, len(task_names))),
                  edgecolor='black', linewidth=0.5, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Accuracy (%)', fontsize=13)
    ax.set_title('SGFR LeafNet: Per-Task Accuracy (mean ± std, n=10)', fontsize=15, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.axhline(y=np.mean(means), color='red', linestyle='--', linewidth=2,
               label=f'Average: {np.mean(means):.1f}%')
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, m + s + 2,
                f'{m:.1f}±{s:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'sgfr_per_task_accuracy.png', bbox_inches='tight')
    plt.close(fig)
    print(f'✅ Saved: sgfr_per_task_accuracy.png')


def plot_bwt_forgetting(results):
    task_names = results[0]['task_names'][:-1]

    bwt_per_task = {t: [] for t in task_names}
    fg_per_task  = {t: [] for t in task_names}

    for run in results:
        run_tasks = run.get('task_names', task_names)[:-1]
        forgetting = run.get('forgetting', {})
        R = run.get('R_matrix', [])
        n_tasks = len(R)

        for i, t in enumerate(run_tasks):
            if i < n_tasks - 1 and i < len(R) and R[i][i] is not None and R[i][n_tasks-1] is not None:
                # BWT_i = R[i][last] - R[i][i]
                r_ii = R[i][i]
                r_ilast = R[i][n_tasks-1]
                bwt_per_task[t].append(r_ilast - r_ii)
            if t in forgetting:
                fg_per_task[t].append(forgetting[t])

    tasks_bwt = [t for t in task_names if bwt_per_task[t]]
    tasks_fg = [t for t in task_names if fg_per_task[t]]
    tasks_valid = [t for t in task_names if bwt_per_task[t] and fg_per_task[t]]

    means_bwt = [np.mean(bwt_per_task[t]) for t in tasks_valid]
    means_fg  = [np.mean(fg_per_task[t])  for t in tasks_valid]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    x = np.arange(len(tasks_valid))
    width = 0.35

    bars1 = axes[0].bar(x - width/2, means_bwt, width,
                        color=['#e74c3c' if v < 0 else '#2ecc71' for v in means_bwt],
                        edgecolor='black', alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tasks_valid, rotation=45, ha='right', fontsize=9)
    axes[0].set_ylabel('BWT (%)', fontsize=12)
    axes[0].set_title('BWT per Task', fontweight='bold')
    axes[0].axhline(y=0, color='black', linestyle='-', linewidth=1)
    axes[0].grid(axis='y', alpha=0.3)

    for bar, v in zip(bars1, means_bwt):
        color = 'white' if abs(v) > 5 else 'black'
        axes[0].text(bar.get_x() + bar.get_width()/2, v + (1 if v > 0 else -2),
                     f'{v:+.1f}%', ha='center', va='bottom' if v > 0 else 'top',
                     fontsize=8, fontweight='bold', color=color)

    bars2 = axes[1].bar(x, means_fg, width, color='#3498db', edgecolor='black', alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tasks_valid, rotation=45, ha='right', fontsize=9)
    axes[1].set_ylabel('Forgetting (%)', fontsize=12)
    axes[1].set_title('Forgetting per Task', fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)

    for bar, v in zip(bars2, means_fg):
        axes[1].text(bar.get_x() + bar.get_width()/2, v + 0.3,
                     f'{v:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

    fig.suptitle('SGFR LeafNet: BWT & Forgetting (n=10)', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'sgfr_bwt_forgetting.png', bbox_inches='tight')
    plt.close(fig)
    print(f'✅ Saved: sgfr_bwt_forgetting.png')


def plot_r_matrix(results):
    """Heatmap: Mean R-matrix"""
    task_names = results[0]['task_names']
    n = len(task_names)
    R_mean = np.zeros((n, n))

    for run in results:
        R = run.get('R_matrix', [])
        for i in range(min(len(R), n)):
            for j in range(min(len(R[i]), n)):
                if R[i][j] is not None:
                    R_mean[i][j] += R[i][j]
    R_mean /= len(results)

    fig, ax = plt.subplots(figsize=(14, 12))

    cax = ax.imshow(R_mean, cmap='YlOrRd', aspect='auto')
    fig.colorbar(cax, ax=ax, label='Accuracy (%)')

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(task_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(task_names, fontsize=9)

    for i in range(n):
        for j in range(i, n):
            if R_mean[i][j] > 0:
                ax.text(j, i, f'{R_mean[i][j]:.1f}', ha='center', va='center',
                       fontsize=8, fontweight='bold',
                       color='white' if R_mean[i][j] > 60 else 'black')

    ax.set_title('SGFR LeafNet: Mean Accuracy Matrix (R)\n(n=10 runs)', fontsize=15, fontweight='bold')
    ax.set_xlabel('After Task', fontsize=12)
    ax.set_ylabel('Task', fontsize=12)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'sgfr_r_matrix.png', bbox_inches='tight')
    plt.close(fig)
    print(f'✅ Saved: sgfr_r_matrix.png')


def plot_accuracy_evolution(results):
    task_names = results[0]['task_names']
    n = len(task_names)

    fig, ax = plt.subplots(figsize=(16, 9))

    colors = plt.cm.tab10(np.linspace(0, 1, n))
    for i, task in enumerate(task_names):
        accs = []
        for run in results:
            R = run.get('R_matrix', [])
            if i < len(R):
                task_accs = [R[i][j] if j >= i and R[i][j] is not None else None for j in range(len(R[i]))]
                if task_accs:
                    valid = [a for a in task_accs if a is not None]
                    if valid:
                        accs.append(valid)

        if accs:
            max_len = max(len(a) for a in accs)
            mean_accs = []
            for j in range(max_len):
                vals = [a[j] for a in accs if j < len(a)]
                if vals:
                    mean_accs.append(np.mean(vals))

            x = range(i, i + len(mean_accs))
            ax.plot(x, mean_accs, marker='o', linewidth=2, markersize=6,
                    color=colors[i], label=task, alpha=0.85)

    ax.set_xlabel('Task Index', fontsize=13)
    ax.set_ylabel('Accuracy (%)', fontsize=13)
    ax.set_title('SGFR LeafNet: Accuracy Evolution per Task (n=10)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=9, ncol=2, loc='lower right')
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'sgfr_accuracy_evolution.png', bbox_inches='tight')
    plt.close(fig)
    print(f'✅ Saved: sgfr_accuracy_evolution.png')


def plot_metrics_distribution(results):
    metrics = {
        'Avg Acc': [r['avg_acc'] for r in results],
        'BWT':     [r['bwt'] for r in results],
        'Avg Fg':  [r['avg_forgetting'] for r in results],
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    labels = list(metrics.keys())
    colors = ['#2ecc71', '#e74c3c', '#3498db']

    for ax, (label, values), color in zip(axes, metrics.items(), colors):
        bp = ax.boxplot(values, patch_artist=True, notch=True, widths=0.5)
        bp['boxes'][0].set_facecolor(color)
        bp['boxes'][0].set_alpha(0.7)
        bp['medians'][0].set_color('black')
        bp['medians'][0].set_linewidth(2)

        ax.set_ylabel(label, fontsize=12)
        ax.set_title(f'{label}\nμ={np.mean(values):.2f}  σ={np.std(values, ddof=1):.2f}',
                     fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        for v in values:
            ax.plot(1, v, 'ko', alpha=0.4, markersize=5)

    fig.suptitle('SGFR LeafNet: Metrics Distribution (n=10)', fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'sgfr_metrics_distribution.png', bbox_inches='tight')
    plt.close(fig)
    print(f'✅ Saved: sgfr_metrics_distribution.png')


def main():
    print(f'Loading results from {RESULTS_PATH}...')
    results = load_data()
    print(f'Loaded {len(results)} runs')

    print('\nGenerating plots...')
    plot_per_task_accuracy(results)
    plot_bwt_forgetting(results)
    plot_r_matrix(results)
    plot_accuracy_evolution(results)
    plot_metrics_distribution(results)

    print(f'\n✅ All plots saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
