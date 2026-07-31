"""
Сравнительная таблица: наши методы (Sequential, Combined) vs SOTA (EWC, LwF, iCaRL).

Читает:
  - reports/aggregate_metrics.txt      — наши результаты (mean ± std)
  - reports/mammoth/*_results.json     — SOTA результаты

Сохраняет:
  - reports/comparison_table.txt
  - reports/plots/comparison_sota.png

Запуск:
    PYTHONUTF8=1 python mammoth_integration/compare_sota.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ── Пути ──────────────────────────────────────────────────────────────────────
AGG_PATH    = ROOT / 'reports' / 'aggregate_metrics.txt'
MAMMOTH_DIR = ROOT / 'reports' / 'mammoth'
OUT_TXT     = ROOT / 'reports' / 'comparison_table.txt'
OUT_PNG     = ROOT / 'reports' / 'plots' / 'comparison_sota.png'
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Загрузка результатов наших методов из aggregate_metrics.txt
# ══════════════════════════════════════════════════════════════════════════════
def parse_our_results():
    """
    Парсит aggregate_metrics.txt.
    Возвращает dict: {label: (mean, std)} для ключевых метрик.
    """
    if not AGG_PATH.exists():
        print(f"[WARN] {AGG_PATH} не найден")
        return {}

    results = {}
    with open(AGG_PATH, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            # Строки вида:  Stage 3  → PV    93.07023% ± 3.51087%
            if '±' in line and '%' in line:
                parts = line.split('%')
                try:
                    # mean
                    mean_part = parts[0].rsplit(None, 1)[-1]
                    mean = float(mean_part)
                    # std
                    std_part = parts[1].replace('±', '').strip().split()[0]
                    std = float(std_part)
                    # label
                    label = line[:line.rfind(mean_part)].strip().rstrip()
                    results[label] = (mean, std)
                except (ValueError, IndexError):
                    continue
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Загрузка результатов SOTA методов
# ══════════════════════════════════════════════════════════════════════════════
def load_sota_results():
    """
    Читает все *_results.json из reports/mammoth/.
    Возвращает dict: {method_name: {metric: (mean, std)}}
    """
    sota = {}
    if not MAMMOTH_DIR.exists():
        return sota

    TASK_NAMES = ['PlantVillage', 'PlantDoc', 'TomatoVillage']

    for json_path in sorted(MAMMOTH_DIR.glob('*_results.json')):
        method = json_path.stem.replace('_results', '').upper()
        with open(json_path, encoding='utf-8') as f:
            runs = json.load(f)

        if not runs:
            continue

        metrics = {}
        for name in TASK_NAMES:
            vals = [r['accuracy'].get(name, None) for r in runs
                    if r.get('accuracy', {}).get(name) is not None]
            if vals:
                metrics[f'acc_{name}'] = (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

        bwts = [r['bwt'] for r in runs if 'bwt' in r]
        if bwts:
            metrics['bwt'] = (np.mean(bwts), np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0)

        avgs = [r['avg_forgetting'] for r in runs if 'avg_forgetting' in r]
        if avgs:
            metrics['avg_f'] = (np.mean(avgs), np.std(avgs, ddof=1) if len(avgs) > 1 else 0.0)

        n_runs = len(runs)
        metrics['n_runs'] = n_runs
        sota[method] = metrics

    return sota


# ══════════════════════════════════════════════════════════════════════════════
# Построение сравнительной таблицы
# ══════════════════════════════════════════════════════════════════════════════
def build_table(our_results, sota_results):
    def fmt(mean, std, n=1):
        if n > 1:
            return f"{mean:.2f}% ± {std:.2f}%"
        return f"{mean:.2f}%"

    lines = []
    sep = '═' * 90

    lines.append(sep)
    lines.append('  СРАВНИТЕЛЬНАЯ ТАБЛИЦА: Наши методы vs SOTA CL')
    lines.append('  Датасеты: PlantVillage (PV) | PlantDoc (PD) | TomatoVillage (TV)')
    lines.append(sep)

    # ── Accuracy Table ────────────────────────────────────────────────────────
    col_w = 22
    header = (f"{'Метод':<25} {'PV (final)':<{col_w}} "
              f"{'PD (final)':<{col_w}} {'TV (final)':<{col_w}} {'BWT':<15} {'Avg F'}")
    lines.append('')
    lines.append('  Accuracy на финальном этапе обучения (mean ± std):')
    lines.append('  ' + '─' * 88)
    lines.append('  ' + header)
    lines.append('  ' + '─' * 88)

    # Наши методы — фиксированные строки из aggregate_metrics.txt
    OUR_ROWS = [
        ('Sequential (Lower bound)', 'Stage 3  → PV', 'Stage 3  → PD', 'Stage 3  → TV',
         'Sequential', 'Sequential Avg F'),
        ('Joint Training (Upper bound)', 'Stage 3c → PV', 'Stage 3c → PD', 'Stage 3c → TV',
         'Combined', 'Combined Avg F'),
    ]

    for method_name, pv_key, pd_key, tv_key, bwt_key, f_key in OUR_ROWS:
        pv  = our_results.get(pv_key)
        pd_ = our_results.get(pd_key)
        tv  = our_results.get(tv_key)
        bwt = our_results.get(bwt_key)
        f   = our_results.get(f_key)

        pv_s  = f"{pv[0]:.2f}% ±{pv[1]:.2f}%"   if pv  else 'N/A'
        pd_s  = f"{pd_[0]:.2f}% ±{pd_[1]:.2f}%"  if pd_ else 'N/A'
        tv_s  = f"{tv[0]:.2f}% ±{tv[1]:.2f}%"   if tv  else 'N/A'
        bwt_s = f"{bwt[0]:.2f}%"                  if bwt else 'N/A'
        f_s   = f"{f[0]:.2f}%"                    if f   else 'N/A'

        lines.append(f"  {method_name:<25} {pv_s:<{col_w}} {pd_s:<{col_w}} "
                     f"{tv_s:<{col_w}} {bwt_s:<15} {f_s}")

    lines.append('  ' + '─' * 88)

    # SOTA методы
    if sota_results:
        for method, metrics in sota_results.items():
            n = metrics.get('n_runs', 1)
            pv_m, pv_s   = metrics.get('acc_PlantVillage', (None, None))
            pd_m, pd_s   = metrics.get('acc_PlantDoc', (None, None))
            tv_m, tv_s   = metrics.get('acc_TomatoVillage', (None, None))
            bwt_m, bwt_s = metrics.get('bwt', (None, None))
            f_m, f_s     = metrics.get('avg_f', (None, None))

            pv_str  = f"{pv_m:.2f}% ±{pv_s:.2f}%"   if pv_m  is not None else 'N/A'
            pd_str  = f"{pd_m:.2f}% ±{pd_s:.2f}%"   if pd_m  is not None else 'N/A'
            tv_str  = f"{tv_m:.2f}% ±{tv_s:.2f}%"   if tv_m  is not None else 'N/A'
            bwt_str = f"{bwt_m:.2f}%"                if bwt_m is not None else 'N/A'
            f_str   = f"{f_m:.2f}%"                  if f_m   is not None else 'N/A'

            label = f"{method} (n={n})"
            lines.append(f"  {label:<25} {pv_str:<{col_w}} {pd_str:<{col_w}} "
                         f"{tv_str:<{col_w}} {bwt_str:<15} {f_str}")
    else:
        lines.append('  [Нет данных SOTA — запустите run_mammoth.py]')

    lines.append('  ' + '─' * 88)
    lines.append('')
    lines.append('  Легенда:')
    lines.append('    BWT > 0  → backward transfer (хорошо)')
    lines.append('    BWT < 0  → катастрофическое забывание')
    lines.append('    Avg F > 0 → forgetting measure (меньше = лучше)')
    lines.append(sep)

    return '\n'.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# График сравнения
# ══════════════════════════════════════════════════════════════════════════════
def plot_comparison(our_results, sota_results):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib не найден, пропускаем построение графика")
        return

    plt.rcParams.update({
        'figure.dpi': 150, 'font.size': 10,
        'axes.grid': True, 'grid.alpha': 0.35,
        'axes.spines.top': False, 'axes.spines.right': False,
    })

    DATASETS = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
    LABELS = ['PV', 'PD', 'TV']

    # Собрать данные для каждого метода
    methods = {}

    # Наши
    seq_pv = our_results.get('Stage 3  → PV', (None, None))
    seq_pd = our_results.get('Stage 3  → PD', (None, None))
    seq_tv = our_results.get('Stage 3  → TV', (None, None))
    if all(v[0] is not None for v in [seq_pv, seq_pd, seq_tv]):
        methods['Sequential\n(Naive FT)'] = {
            'means': [seq_pv[0], seq_pd[0], seq_tv[0]],
            'stds':  [seq_pv[1], seq_pd[1], seq_tv[1]],
            'color': '#E07B54',
        }

    comb_pv = our_results.get('Stage 3c → PV', (None, None))
    comb_pd = our_results.get('Stage 3c → PD', (None, None))
    comb_tv = our_results.get('Stage 3c → TV', (None, None))
    if all(v[0] is not None for v in [comb_pv, comb_pd, comb_tv]):
        methods['Joint\nTraining'] = {
            'means': [comb_pv[0], comb_pd[0], comb_tv[0]],
            'stds':  [comb_pv[1], comb_pd[1], comb_tv[1]],
            'color': '#5B9BD5',
        }

    # SOTA
    SOTA_COLORS = {'EWC': '#9B59B6', 'LWF': '#2ECC71', 'ICARL': '#E74C3C',
                   'EASE': '#1ABC9C', 'INFLORA': '#F39C12',
                   'DER': '#3498DB', 'DERPP': '#8E44AD'}
    for method, metrics in sota_results.items():
        means, stds = [], []
        for ds in DATASETS:
            m, s = metrics.get(f'acc_{ds}', (0.0, 0.0))
            means.append(m if m is not None else 0.0)
            stds.append(s if s is not None else 0.0)
        methods[method] = {
            'means': means,
            'stds':  stds,
            'color': SOTA_COLORS.get(method.upper(), '#95A5A6'),
        }

    if not methods:
        print("[WARN] Нет данных для графика")
        return

    n_methods = len(methods)
    n_groups  = len(DATASETS)
    x = np.arange(n_groups)
    total_width = 0.8
    bar_width   = total_width / n_methods

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (name, data) in enumerate(methods.items()):
        offset = (i - n_methods / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, data['means'], bar_width,
                      yerr=data['stds'], capsize=4,
                      color=data['color'], alpha=0.85, label=name,
                      error_kw=dict(linewidth=1.2))
        for bar, m in zip(bars, data['means']):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.5,
                    f'{m:.1f}', ha='center', va='bottom', fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_title('Сравнение методов Continual Learning\n'
                 '(финальная accuracy на каждом датасете, mean ± std)', fontsize=12)
    ax.legend(fontsize=8, loc='upper right', ncol=2)

    fig.tight_layout()
    fig.savefig(OUT_PNG)
    plt.close(fig)
    print(f"[OK] График сохранён: {OUT_PNG}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("Загрузка результатов...")
    our    = parse_our_results()
    sota   = load_sota_results()

    print(f"  Наши метрики: {len(our)} строк")
    print(f"  SOTA методы: {list(sota.keys())}")

    table = build_table(our, sota)
    print('\n' + table)

    with open(OUT_TXT, 'w', encoding='utf-8') as f:
        f.write(table)
    print(f"\n[OK] Таблица сохранена: {OUT_TXT}")

    plot_comparison(our, sota)


if __name__ == '__main__':
    main()
