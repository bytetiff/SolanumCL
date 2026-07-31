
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
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({
    'font.family':     'DejaVu Sans',
    'font.size':       11,
    'axes.titlesize':  12,
    'axes.labelsize':  11,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 10,
    'figure.dpi':      150,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
})

COLORS = {
    'Naive FT': '#9C27B0',
    'GACL':     '#FF9800',
    'EASE':     '#E91E63',
    'DER++':    '#00BCD4',
    'SGFR':     '#2196F3',
    'FeCAM':    '#4CAF50',
}

TASK_NAMES = [
    'Tomato', 'Potato', 'Pepper', 'Apple', 'Grape',
    'Cassava', 'Mango', 'Cashew', 'Coffee', 'Tea',
    'OtherBig', 'Other', 'Maize', 'Sugarcane',
]
SHORT_NAMES = [
    'Tom', 'Pot', 'Pep', 'App', 'Grp',
    'Cas', 'Mng', 'Csh', 'Cof', 'Tea',
    'OtB', 'Oth', 'Mze', 'Sgc',
]

RUNS_BASE = ROOT / 'reports' / 'runs'
OUT_DIR   = ROOT / 'reports' / 'plots' / 'icdm'


# Data loading helpers

def load_runs(run_dir: Path):
    return [json.load(open(p)) for p in sorted(run_dir.glob('run_*_result.json'))]


def mean_std(runs, key):
    vals = [r[key] for r in runs if key in r]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def mean_r_matrix(runs):
    """Average R_matrix across runs. Returns np.ndarray [T, T]."""
    mats = []
    for r in runs:
        if 'R_matrix' not in r or r['R_matrix'] is None:
            continue
        # Replace None entries with nan
        raw = r['R_matrix']
        mat = np.array([[v if v is not None else np.nan for v in row] for row in raw],
                       dtype=float)
        mats.append(mat)
    if not mats:
        return None
    arr = np.stack(mats, axis=0)
    return np.nanmean(arr, axis=0)


def per_task_forgetting(runs):
    """Returns {task_name: (mean, std)} for forgetting per task."""
    keys = list(runs[0].get('forgetting', {}).keys())
    result = {}
    for k in keys:
        vals = [r['forgetting'][k] for r in runs if 'forgetting' in r and k in r['forgetting']]
        result[k] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)
    return result


def load_all():
    dirs = {
        'Naive FT': RUNS_BASE / 'naiveft_leafnet_e10_imgnet',
        'GACL':     RUNS_BASE / 'gacl_leafnet_r1.0_imgnet',
        'EASE':     RUNS_BASE / 'ease_leafnet_b64_imgnet',
        'DER++':    RUNS_BASE / 'derpp_leafnet_imgnet',
        'SGFR':     RUNS_BASE / 'sgfr_leafnet_psize_imgnet_ae5000',
        'FeCAM':    RUNS_BASE / 'fecam_leafnet_imgnet',
    }

    data = {}
    for name, d in dirs.items():
        if not d.exists():
            continue
        runs = load_runs(d)
        if not runs:
            continue

        faa_m, faa_s = mean_std(runs, 'avg_acc')
        bwt_m, bwt_s = mean_std(runs, 'bwt')
        fm_vals = [r['avg_forgetting'] for r in runs if 'avg_forgetting' in r]
        fm_m = statistics.mean(fm_vals)   if fm_vals else None
        fm_s = (statistics.stdev(fm_vals) if len(fm_vals) > 1 else 0.0) if fm_vals else None

        b1_vals  = [r['inference_ms_b1']  for r in runs if r.get('inference_ms_b1')]
        b32_vals = [r['inference_ms_b32'] for r in runs if r.get('inference_ms_b32')]
        infer_b1  = statistics.mean(b1_vals)  if b1_vals  else None
        infer_b32 = statistics.mean(b32_vals) if b32_vals else None

        # Fall back to benchmark JSON (covers SGFR and Naive FT which share same arch)
        bench_path = RUNS_BASE.parent / 'inference_benchmark.json'
        if bench_path.exists() and (infer_b1 is None or infer_b32 is None):
            bench = json.load(open(bench_path))['results']
            bkey  = 'SGFR' if name == 'Naive FT' else name
            if bkey in bench:
                infer_b1  = infer_b1  or bench[bkey]['ms_b1']
                infer_b32 = infer_b32 or bench[bkey].get('ms_b32')

        # Memory footprint
        if name == 'EASE':
            mem_vals = [r.get('adapter_mb', 0) for r in runs if r.get('adapter_mb')]
        elif name == 'Naive FT':
            mem_vals = []
        else:
            mem_vals = [r.get('buffer_mb', 0) for r in runs if r.get('buffer_mb')]
        mem_m = statistics.mean(mem_vals) if mem_vals else (0.27 if name == 'Naive FT' else None)

        data[name] = {
            'runs':          runs,
            'n':             len(runs),
            'faa':           (faa_m, faa_s),
            'bwt':           (bwt_m, bwt_s),
            'fm':            (fm_m,  fm_s),
            'infer_b1':      infer_b1,
            'infer_b32':     infer_b32,
            'mem_mb':        mem_m,
            'R_mean':        mean_r_matrix(runs),
            'forgetting_pt': per_task_forgetting(runs),
        }
        b1s  = f'{infer_b1:.1f}ms'  if infer_b1  else 'N/A'
        b32s = f'{infer_b32:.3f}ms' if infer_b32 else 'N/A'
        mems = f'{mem_m:.1f}MB'     if mem_m     else 'N/A'
        print(f'  {name}: n={len(runs)}  FAA={faa_m:.2f}  BWT={bwt_m:+.2f}  '
              f'b1={b1s}  b32={b32s}  mem={mems}')

    return data


# Fig 1: Summary bars (FAA / BWT / FM)

def fig1_summary_bars(data: dict, out: Path):
    names  = list(data.keys())
    colors = [COLORS[n] for n in names]
    x = np.arange(len(names))
    w = 0.55

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fig.suptitle('CL Methods on LeafNet (88 classes, 14 tasks)', fontweight='bold', y=1.02)

    metrics = [
        ('faa', 'Final Average Accuracy (FAA ↑)', 'Accuracy (%)', 0, 100, False),
        ('bwt', 'Backward Transfer (BWT)', 'BWT (%)', None, None, True),
        ('fm',  'Forgetting Measure (FM ↓)', 'FM (%)', 0, None, False),
    ]

    for ax, (key, title, ylabel, ymin, ymax, center_zero) in zip(axes, metrics):
        means = [data[n][key][0] for n in names]
        stds  = [data[n][key][1] if data[n][key][1] else 0 for n in names]
        bars  = ax.bar(x, means, w, yerr=stds, capsize=5, color=colors,
                       edgecolor='white', linewidth=0.5,
                       error_kw={'elinewidth': 1.5, 'capthick': 1.5})
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x); ax.set_xticklabels(names, fontweight='bold')

        if center_zero:
            ax.axhline(0, color='#555', lw=1.2, linestyle='--', alpha=0.6)
            yabs = max(abs(m) for m in means) + max(stds) + 4
            ax.set_ylim(-yabs, yabs)
        else:
            ax.axhline(0, color='#ddd', lw=0.8)
            if ymin is not None: ax.set_ylim(bottom=ymin)
            if ymax is not None: ax.set_ylim(top=ymax)

        for bar, m, s in zip(bars, means, stds):
            if center_zero:
                ya = bar.get_height() + (s + 1.5 if m >= 0 else -(s + 1.5))
                va = 'bottom' if m >= 0 else 'top'
            else:
                ya = bar.get_height() + s + (0.5 if key == 'fm' else 1.5)
                va = 'bottom'
            ax.text(bar.get_x() + bar.get_width()/2, ya,
                    f'{m:+.1f}' if center_zero else f'{m:.1f}',
                    ha='center', va=va, fontsize=9.5, fontweight='bold')

    fig.tight_layout()
    fig.savefig(str(out), bbox_inches='tight')
    plt.close(fig)
    print(f'  {out.name}')


# Fig 2: R[i][j] heatmaps

def fig2_r_matrix(data: dict, out: Path):
    methods = {n: d for n, d in data.items() if d['R_mean'] is not None}
    n_m = len(methods)
    T   = 14

    fig, axes = plt.subplots(1, n_m, figsize=(5.5 * n_m, 5.2))
    if n_m == 1:
        axes = [axes]

    cmap = LinearSegmentedColormap.from_list(
        'rmat', ['#1a1a2e', '#16213e', '#0f3460', '#533483',
                 '#e94560', '#f5a623', '#f8e71c', '#ffffff'], N=256)

    for ax, (name, d) in zip(axes, methods.items()):
        R = d['R_mean']
        # Mask upper triangle (not yet seen tasks) with NaN
        R_masked = R.copy().astype(float)
        for i in range(T):
            for j in range(i + 1, T):
                R_masked[i, j] = np.nan

        im = ax.imshow(R_masked, cmap='RdYlGn', vmin=0, vmax=100,
                       aspect='auto', interpolation='nearest')
        ax.set_title(f'{name}  (n={d["n"]})', fontweight='bold')
        ax.set_xticks(range(T)); ax.set_xticklabels(SHORT_NAMES, rotation=45, ha='right', fontsize=8)
        ax.set_yticks(range(T)); ax.set_yticklabels(SHORT_NAMES, fontsize=8)
        ax.set_xlabel('Evaluated after task →')
        ax.set_ylabel('← Task being evaluated')

        # Diagonal marker
        for i in range(T):
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1,
                         fill=False, edgecolor='white', linewidth=1.5))

        # Colorbar
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Accuracy (%)', fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    fig.suptitle('R[i][j]: Accuracy on task i after training on task j\n'
                 'Diagonal = R[i][i], sub-diagonal = forgetting',
                 fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(str(out), bbox_inches='tight')
    plt.close(fig)
    print(f'  {out.name}')


def fig3_pareto(data: dict, out: Path):
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for name, d in data.items():
        infer = d['infer_b1']
        if infer is None or d['faa'][0] is None:
            continue
        faa_m, faa_s = d['faa']
        mem = d['mem_mb'] or 5.0
        color = COLORS[name]

        size = max(mem * 18, 80)
        ax.scatter(infer, faa_m, s=size, color=color,
                   alpha=0.85, edgecolors='white', linewidths=1.5,
                   zorder=5, label=f'{name}  ({mem:.1f} MB)')
        ax.errorbar(infer, faa_m, yerr=faa_s,
                    fmt='none', color=color, elinewidth=1.5, capsize=4, zorder=4)
        ax.annotate(name, (infer, faa_m),
                    textcoords='offset points', xytext=(8, 5),
                    fontsize=10, fontweight='bold', color=color)

    ax.set_xlabel('Inference latency (ms/image, batch=1)  →  lower is better')
    ax.set_ylabel('Final Average Accuracy (FAA %)  →  higher is better')
    ax.set_title('Pareto: Accuracy vs Inference Cost\nBubble size ∝ memory footprint (MB)',
                 fontweight='bold')
    ax.legend(loc='lower right', title='Method (memory)', framealpha=0.9)

    vals = [d['infer_b1'] for d in data.values() if d['infer_b1']]
    if vals and max(vals) / min(vals) > 8:
        ax.set_xscale('log')
        ax.set_xlabel('Inference latency (ms/image, batch=1, log scale)  →  lower is better')

    fig.tight_layout()
    fig.savefig(str(out), bbox_inches='tight')
    plt.close(fig)
    print(f'  {out.name}')


def fig3b_inference_comparison(data: dict, out: Path):
    """Bar chart: b1 and b32 inference latency side by side for each method."""
    names  = list(data.keys())
    colors = [COLORS[n] for n in names]
    x      = np.arange(len(names))
    w      = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle('Inference Latency Comparison', fontweight='bold', y=1.01)

    for ax, (batch_key, batch_label, note) in zip(axes, [
        ('infer_b1',  'batch=1 (ms/image)',  'single image'),
        ('infer_b32', 'batch=32 (ms/image)', 'per-image in batch of 32'),
    ]):
        vals = [data[n].get(batch_key) for n in names]
        has  = [v is not None for v in vals]

        bars = ax.bar(
            [xi for xi, h in zip(x, has) if h],
            [v for v in vals if v is not None],
            w * 1.8,
            color=[c for c, h in zip(colors, has) if h],
            edgecolor='white', linewidth=0.5,
        )
        ax.set_title(f'{batch_label}\n({note})')
        ax.set_ylabel('Latency (ms)')
        ax.set_xticks([xi for xi, h in zip(x, has) if h])
        ax.set_xticklabels([n for n, h in zip(names, has) if h], fontweight='bold')
        ax.axhline(0, color='#ddd', lw=0.8)

        present_vals = [v for v in vals if v is not None]
        if present_vals and max(present_vals) / min(present_vals) > 8:
            ax.set_yscale('log')
            ax.set_ylabel('Latency (ms, log scale)')

        for bar, v in zip(bars, [v for v in vals if v is not None]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.04,
                    f'{v:.1f}', ha='center', va='bottom',
                    fontsize=9.5, fontweight='bold')

        # Note missing data
        missing = [n for n, h in zip(names, has) if not h]
        if missing:
            ax.text(0.98, 0.97, f'N/A: {", ".join(missing)}',
                    transform=ax.transAxes, fontsize=8, color='#999',
                    ha='right', va='top')

    fig.tight_layout()
    fig.savefig(str(out), bbox_inches='tight')
    plt.close(fig)
    print(f'  {out.name}')


def _faa_curve(R_mean: np.ndarray) -> list:
    """
    FAA after task t = mean of R[0..t][t] (accuracy on all seen tasks at time t).
    Uses diagonal and sub-matrix to compute average accuracy at each step.
    """
    T = R_mean.shape[1]
    curve = []
    for t in range(T):
        # Average accuracy on tasks 0..t evaluated after task t
        accs = [R_mean[i, t] for i in range(t + 1) if not np.isnan(R_mean[i, t])]
        curve.append(np.mean(accs) if accs else 0.0)
    return curve


def fig4_faa_dynamics(data: dict, out: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    T = 14

    for name, d in data.items():
        if d['R_mean'] is None:
            continue
        curve = _faa_curve(d['R_mean'])
        color = COLORS[name]
        ax.plot(range(T), curve, 'o-', color=color, linewidth=2,
                markersize=5, label=name, zorder=5)

    ax.set_xticks(range(T))
    ax.set_xticklabels(SHORT_NAMES, rotation=30, ha='right')
    ax.set_xlabel('Task sequence →')
    ax.set_ylabel('Average Accuracy on all seen tasks (%)')
    ax.set_title('CIL Learning Curve: Average Accuracy after each task', fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(loc='lower left', framealpha=0.9)
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(str(out), bbox_inches='tight')
    plt.close(fig)
    print(f'  {out.name}')


# Fig 5: Per-task forgetting bar chart

def fig5_per_task_forgetting(data: dict, out: Path):
    # Only methods that have forgetting data
    methods = {n: d for n, d in data.items() if d['forgetting_pt']}
    n_m = len(methods)
    names = list(methods.keys())

    ref_tasks = TASK_NAMES[:-1]  # last task has no subsequent, FM undefined

    x = np.arange(len(ref_tasks))
    total_w = 0.72
    w = total_w / n_m

    fig, ax = plt.subplots(figsize=(14, 5))

    for i, name in enumerate(names):
        pt = methods[name]['forgetting_pt']
        means = [pt.get(t, (0, 0))[0] for t in ref_tasks]
        stds  = [pt.get(t, (0, 0))[1] for t in ref_tasks]
        offset = (i - (n_m - 1) / 2) * w
        ax.bar(x + offset, means, w, yerr=stds, capsize=3,
               label=name, color=COLORS.get(name, '#888'),
               edgecolor='white', linewidth=0.3,
               error_kw={'elinewidth': 1.0, 'alpha': 0.7})

    ax.set_title('Per-Task Forgetting: max accuracy drop after training subsequent tasks',
                 fontweight='bold')
    ax.set_ylabel('Forgetting (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(ref_tasks, rotation=30, ha='right')
    ax.set_ylim(bottom=0)
    ax.axhline(0, color='#ddd', lw=0.8)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(axis='y', alpha=0.25)

    fig.tight_layout()
    fig.savefig(str(out), bbox_inches='tight')
    plt.close(fig)
    print(f'  {out.name}')


# Print summary table

def print_table(data: dict):
    print()
    print('=' * 90)
    print(f'  {"Method":<8} {"n":>4}  {"FAA":>14}  {"BWT":>14}  {"FM":>12}  '
          f'{"b1(ms)":>8}  {"b32(ms)":>9}  {"Mem(MB)":>9}')
    print('  ' + '-' * 86)
    for name, d in data.items():
        faa_m, faa_s = d['faa']
        bwt_m, bwt_s = d['bwt']
        fm_m,  fm_s  = d['fm'] if d['fm'][0] is not None else (float('nan'), 0)
        b1  = f'{d["infer_b1"]:.1f}'  if d['infer_b1']  else 'N/A'
        b32 = f'{d["infer_b32"]:.3f}' if d['infer_b32'] else 'N/A'
        mem = f'{d["mem_mb"]:.1f}'    if d['mem_mb']    else 'N/A'
        print(f'  {name:<8} {d["n"]:>4}  '
              f'{faa_m:6.2f} ±{faa_s:5.2f}%  '
              f'{bwt_m:+6.2f} ±{bwt_s:5.2f}%  '
              f'{fm_m:5.2f} ±{fm_s:4.2f}%  '
              f'{b1:>8}  {b32:>9}  {mem:>9}')
    print('=' * 90)
    print()


# Main

if __name__ == '__main__':
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print('Loading results...')
    data = load_all()

    print_table(data)

    print('Generating figures...')
    fig1_summary_bars(data,            OUT_DIR / 'fig1_summary_bars.png')
    fig2_r_matrix(data,                OUT_DIR / 'fig2_r_matrix_heatmaps.png')
    fig3_pareto(data,                  OUT_DIR / 'fig3_pareto.png')
    fig3b_inference_comparison(data,   OUT_DIR / 'fig3b_inference_comparison.png')
    fig4_faa_dynamics(data,            OUT_DIR / 'fig4_faa_dynamics.png')
    fig5_per_task_forgetting(data,     OUT_DIR / 'fig5_per_task_forgetting.png')

    print(f'\nAll figures → {OUT_DIR}/')
