
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

OUT_TXT = ROOT / 'reports' / 'comparison_sgfr_vs_naive.txt'
OUT_PNG = ROOT / 'reports' / 'plots' / 'comparison_sgfr_vs_naive.png'
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)


def load_naive_ft():
    runs_dir = ROOT / 'reports' / 'runs'
    pv_vals, pd_vals, tv_vals, bwt_vals = [], [], [], []

    for run_dir in sorted(runs_dir.glob('run_*')):
        mf = run_dir / 'metrics.json'
        if not mf.exists():
            continue
        with open(mf, encoding='utf-8') as f:
            d = json.load(f)
        acc = d.get('accuracy', {})
        bwt = d.get('bwt', {})
        if 'stage3_pv' in acc:
            pv_vals.append(acc['stage3_pv'] * 100)
        if 'stage3_pd' in acc:
            pd_vals.append(acc['stage3_pd'] * 100)
        if 'stage3_tv' in acc:
            tv_vals.append(acc['stage3_tv'] * 100)
        if 'sequential' in bwt:
            bwt_vals.append(bwt['sequential'] * 100)

    def stats(vals):
        if not vals:
            return None, None
        a = np.array(vals)
        return float(np.mean(a)), float(np.std(a, ddof=1) if len(a) > 1 else 0.0)

    return {
        'n': len(pv_vals),
        'PV':  stats(pv_vals),
        'PD':  stats(pd_vals),
        'TV':  stats(tv_vals),
        'BWT': stats(bwt_vals),
    }


def load_sgfr_v2():
    json_path = ROOT / 'reports' / 'runs' / 'sgfr' / 'sgfr_sgfr_b50_results.json'
    if not json_path.exists():
        print(f"[ERROR] Не найден: {json_path}")
        sys.exit(1)

    with open(json_path, encoding='utf-8') as f:
        runs = json.load(f)

    pv_vals  = [r['accuracy']['PlantVillage']    for r in runs]
    pd_vals  = [r['accuracy']['PlantDoc']        for r in runs]
    tv_vals  = [r['accuracy']['TomatoVillage']   for r in runs]
    bwt_vals = [r['bwt']                         for r in runs]

    def stats(vals):
        a = np.array(vals)
        return float(np.mean(a)), float(np.std(a, ddof=1) if len(a) > 1 else 0.0)

    return {
        'n': len(runs),
        'PV':  stats(pv_vals),
        'PD':  stats(pd_vals),
        'TV':  stats(tv_vals),
        'BWT': stats(bwt_vals),
    }


def build_table(all_methods):
    """all_methods: list of (name, data_dict, color)"""
    def fmt(mean, std):
        if mean is None:
            return 'N/A'
        return f"{mean:.2f}% ± {std:.2f}%"

    sep = '═' * 88
    run_info = '  |  '.join(f"{name}: n={data['n']}" for name, data, _ in all_methods)
    lines = [
        sep,
        '  Сравнение методов Continual Learning',
        '  Датасеты: PlantVillage (PV) | PlantDoc (PD) | TomatoVillage (TV)',
        f'  {run_info}',
        sep,
        '',
        f"  {'Метод':<26} {'PV':>20} {'PD':>20} {'TV':>20}  {'BWT':>12}",
        '  ' + '─' * 84,
    ]

    for name, data, _ in all_methods:
        marker = ' *' if 'ours' in name else ''
        lines.append(
            f"  {name + marker:<26} "
            f"{fmt(*data['PV']):>20} "
            f"{fmt(*data['PD']):>20} "
            f"{fmt(*data['TV']):>20}  "
            f"{fmt(*data['BWT']):>12}"
        )

    naive_data = next((d for n, d, _ in all_methods if 'Naive' in n), None)
    sgfr_data  = next((d for n, d, _ in all_methods if 'ours'  in n), None)
    if naive_data and sgfr_data:
        def delta(key):
            d = sgfr_data[key][0] - naive_data[key][0]
            return f"({'+'if d>=0 else ''}{d:.2f}%)"
        lines += [
            '  ' + '─' * 84,
            f"  {'Δ SGFR v2 vs Naive FT':<26} "
            f"{delta('PV'):>20} {delta('PD'):>20} {delta('TV'):>20}  {delta('BWT'):>12}",
        ]

    lines += [
        '  ' + '─' * 84,
        '',
        '  * наш метод',
        '  BWT < 0 → забывание  |  Δ > 0 → SGFR v2 лучше Naive FT',
        sep,
    ]
    return '\n'.join(lines)


def plot_comparison(all_methods):
    """all_methods: list of (name, data_dict, color)"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib не найден, пропускаем график")
        return

    plt.rcParams.update({
        'figure.dpi': 150, 'font.size': 10,
        'axes.grid': True, 'grid.alpha': 0.35,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    datasets = ['PV', 'PD', 'TV']
    dataset_labels = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
    x = np.arange(len(datasets))
    n_methods  = len(all_methods)
    total_width = 0.75
    w = total_width / n_methods

    fig, ax = plt.subplots(figsize=(11, 5))

    for i, (name, data, color) in enumerate(all_methods):
        offset = (i - n_methods / 2 + 0.5) * w
        means = [data[k][0] for k in datasets]
        stds  = [data[k][1] for k in datasets]
        edgecolor = 'black' if 'ours' in name else 'none'
        linewidth = 1.5 if 'ours' in name else 0
        bars = ax.bar(x + offset, means, w, yerr=stds, capsize=4,
                      color=color, alpha=0.85, label=name,
                      edgecolor=edgecolor, linewidth=linewidth,
                      error_kw=dict(linewidth=1.1))
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.2,
                    f'{m:.1f}', ha='center', va='bottom', fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(dataset_labels, fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 118)
    ax.set_title('Сравнение методов Continual Learning (Class-IL)\n'
                 'финальная accuracy, mean ± std  |  backbone: ConvNeXt-Tiny', fontsize=11)
    ax.legend(fontsize=9, loc='upper right')

    fig.tight_layout()
    fig.savefig(OUT_PNG)
    plt.close(fig)
    print(f"[OK] График сохранён: {OUT_PNG}")


def load_mammoth(filename):
    json_path = ROOT / 'reports' / 'mammoth' / filename
    if not json_path.exists():
        return None
    with open(json_path, encoding='utf-8') as f:
        runs = json.load(f)
    if not runs:
        return None

    pv_vals  = [r['accuracy']['PlantVillage']  for r in runs]
    pd_vals  = [r['accuracy']['PlantDoc']      for r in runs]
    tv_vals  = [r['accuracy']['TomatoVillage'] for r in runs]
    bwt_vals = [r['bwt']                       for r in runs]

    def stats(vals):
        a = np.array(vals)
        return float(np.mean(a)), float(np.std(a, ddof=1) if len(a) > 1 else 0.0)

    return {
        'n': len(runs),
        'PV':  stats(pv_vals),
        'PD':  stats(pd_vals),
        'TV':  stats(tv_vals),
        'BWT': stats(bwt_vals),
    }


def main():
    naive   = load_naive_ft()
    sgfr    = load_sgfr_v2()
    ease    = load_mammoth('ease_results.json')
    inflora = load_mammoth('inflora_results.json')

    print(f"Naive FT: {naive['n']} прогонов загружено")
    print(f"SGFR v2:  {sgfr['n']} прогонов загружено")
    if ease:
        print(f"EASE:     {ease['n']} прогонов загружено")
    if inflora:
        print(f"InfLoRA:  {inflora['n']} прогонов загружено")

    all_methods = [
        ('Naive FT (Sequential)',  naive,   '#E07B54'),
        ('EASE (CVPR\'24)',        ease,    '#2ECC71'),
        ('InfLoRA (CVPR\'24)',     inflora, '#F39C12'),
        ('SGFR v2 (ours)',         sgfr,    '#4B9CD3'),
    ]
    all_methods = [(name, data, color) for name, data, color in all_methods if data]

    table = build_table(all_methods)
    print('\n' + table)

    with open(OUT_TXT, 'w', encoding='utf-8') as f:
        f.write(table)
    print(f"\n[OK] Таблица сохранена: {OUT_TXT}")

    plot_comparison(all_methods)


if __name__ == '__main__':
    main()
