"""
Агрегация метрик по всем прогонам эксперимента.

Читает reports/runs/run_*/metrics.json и вычисляет mean ± std
для всех accuracy, BWT, Forgetting Measure.

Для сравнения Sequential vs Combined применяет:
  - Paired t-test Стьюдента (scipy.stats.ttest_rel)
    Нулевая гипотеза H0: mean(seq) == mean(comb)
    p < 0.05 → статистически значимое различие

Запуск:
    python aggregate_metrics.py
    python aggregate_metrics.py --runs-dir reports/runs --out reports/aggregate_metrics.txt
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats


# ─── Загрузка ─────────────────────────────────────────────────────────────────

def load_runs(runs_dir: Path) -> list[dict]:
    jsons = sorted(runs_dir.glob('run_*/metrics.json'))
    if not jsons:
        raise FileNotFoundError(f'Не найдено metrics.json в {runs_dir}/run_*/')
    runs = []
    for p in jsons:
        data = json.loads(p.read_text(encoding='utf-8'))
        runs.append(data)
        print(f'  Loaded: {p}')
    return runs


# ─── Статистика ───────────────────────────────────────────────────────────────

def agg_stats(values: list[float]) -> tuple[float, float]:
    arr = np.array(values)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def collect_key(runs: list[dict], section: str, key: str) -> list[float]:
    return [r[section][key] for r in runs if section in r and key in r[section]]


def paired_ttest(a: list[float], b: list[float]) -> tuple[float, float, str]:
    """
    Paired t-test Стьюдента (двусторонний).
    Возвращает (t-statistic, p-value, significance_label).
    """
    if len(a) < 2 or len(b) < 2 or len(a) != len(b):
        return float('nan'), float('nan'), 'n/a'
    t_stat, p_val = scipy_stats.ttest_rel(a, b)
    if p_val < 0.001:
        sig = '*** (p<0.001)'
    elif p_val < 0.01:
        sig = '**  (p<0.01)'
    elif p_val < 0.05:
        sig = '*   (p<0.05)'
    else:
        sig = 'ns  (p≥0.05)'
    return float(t_stat), float(p_val), sig


# ─── Форматирование ───────────────────────────────────────────────────────────

def fmt(mean: float, std: float) -> str:
    return f'{mean*100:.5f}% ± {std*100:.5f}%'


def fmt_signed(mean: float, std: float) -> str:
    sign = '+' if mean >= 0 else ''
    return f'{sign}{mean*100:.5f}% ± {std*100:.5f}%'


def fmt_ttest(t: float, p: float, sig: str) -> str:
    if np.isnan(t):
        return sig
    return f't={t:+.3f}, p={p:.4f}  {sig}'


# ─── Главная функция ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Агрегация метрик по прогонам')
    parser.add_argument('--runs-dir', default='reports/runs')
    parser.add_argument('--out',      default='reports/aggregate_metrics.txt')
    parser.add_argument('--alpha',    type=float, default=0.05,
                        help='Уровень значимости для t-теста (default: 0.05)')
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    print(f'Загрузка прогонов из: {runs_dir}')
    runs = load_runs(runs_dir)
    n    = len(runs)
    print(f'Прогонов загружено: {n}\n')

    lines = [
        f'Агрегированные метрики  ({n} прогонов)',
        '=' * 80,
        f'  Формат: mean ± std  (n={n})',
        f'  T-тест: paired t-test Стьюдента (двусторонний), α={args.alpha}',
        '',
    ]

    # ─── Accuracy ─────────────────────────────────────────────────────────────
    acc_keys = [
        ('Stage 1  → PV',  'stage1_pv'),
        ('Stage 2  → PV',  'stage2pd_pv'),
        ('Stage 2  → PD',  'stage2pd_pd'),
        ('Stage 2c → PV',  'stage2c_pv'),
        ('Stage 2c → PD',  'stage2c_pd'),
        ('Stage 3  → PV',  'stage3_pv'),
        ('Stage 3  → PD',  'stage3_pd'),
        ('Stage 3  → TV',  'stage3_tv'),
        ('Stage 3c → PV',  'stage3c_pv'),
        ('Stage 3c → PD',  'stage3c_pd'),
        ('Stage 3c → TV',  'stage3c_tv'),
    ]

    lines += [f'{"─"*80}', '  Accuracy', f'{"─"*80}',
              f'  {"Этап / Датасет":<22}  {"Mean ± Std":>42}', f'  {"─"*66}']

    for label, key in acc_keys:
        vals = collect_key(runs, 'accuracy', key)
        if not vals:
            lines.append(f'  {label:<22}  {"нет данных":>42}')
            continue
        m, s = agg_stats(vals)
        lines.append(f'  {label:<22}  {fmt(m, s):>42}')

    # ─── T-тест: Stage 3 seq vs Stage 3c по каждому датасету ─────────────────
    ttest_pairs = [
        ('PV: Stage3 seq vs Stage3c',   'accuracy', 'stage3_pv',  'stage3c_pv'),
        ('PD: Stage3 seq vs Stage3c',   'accuracy', 'stage3_pd',  'stage3c_pd'),
        ('TV: Stage3 seq vs Stage3c',   'accuracy', 'stage3_tv',  'stage3c_tv'),
        ('PV: Stage2pd vs Stage2c',     'accuracy', 'stage2pd_pv','stage2c_pv'),
        ('PD: Stage2pd vs Stage2c',     'accuracy', 'stage2pd_pd','stage2c_pd'),
    ]

    lines += [f'\n{"─"*80}',
              '  T-тест Стьюдента (paired): Sequential vs Combined',
              f'  H0: mean(seq) == mean(comb)  |  α={args.alpha}',
              f'{"─"*80}',
              f'  {"Сравнение":<30}  {"Δmean":>10}  {"T-тест результат":>32}',
              f'  {"─"*76}']

    for label, section, key_a, key_b in ttest_pairs:
        a = collect_key(runs, section, key_a)
        b = collect_key(runs, section, key_b)
        if not a or not b:
            lines.append(f'  {label:<30}  {"нет данных":>44}')
            continue
        delta = np.mean(b) - np.mean(a)   # combined − sequential (положительный = combined лучше)
        sign  = '+' if delta >= 0 else ''
        t, p, sig = paired_ttest(a, b)
        lines.append(
            f'  {label:<30}  {sign}{delta*100:+.5f}%  {fmt_ttest(t, p, sig):>32}')

    # ─── BWT ──────────────────────────────────────────────────────────────────
    lines += [f'\n{"─"*80}', '  Backward Transfer (BWT)', f'{"─"*80}',
              f'  {"Стратегия":<22}  {"Mean ± Std":>42}', f'  {"─"*66}']

    bwt_seq  = collect_key(runs, 'bwt', 'sequential')
    bwt_comb = collect_key(runs, 'bwt', 'combined')
    for label, vals in [('Sequential', bwt_seq), ('Combined', bwt_comb)]:
        if not vals:
            lines.append(f'  {label:<22}  {"нет данных":>42}')
            continue
        m, s = agg_stats(vals)
        lines.append(f'  {label:<22}  {fmt_signed(m, s):>42}')

    if bwt_seq and bwt_comb:
        t, p, sig = paired_ttest(bwt_seq, bwt_comb)
        delta = np.mean(bwt_comb) - np.mean(bwt_seq)
        lines.append(f'\n  T-тест BWT (seq vs comb): Δ={delta*100:+.5f}%  {fmt_ttest(t, p, sig)}')

    # ─── Forgetting Measure ───────────────────────────────────────────────────
    lines += [f'\n{"─"*80}', '  Forgetting Measure (F)', f'{"─"*80}',
              f'  {"Метрика":<22}  {"Mean ± Std":>42}', f'  {"─"*66}']

    f_keys = [
        ('Sequential F(PV)',  'sequential_pv'),
        ('Sequential F(PD)',  'sequential_pd'),
        ('Sequential Avg F',  'sequential_avg'),
        ('Combined F(PV)',    'combined_pv'),
        ('Combined F(PD)',    'combined_pd'),
        ('Combined Avg F',   'combined_avg'),
    ]
    for label, key in f_keys:
        vals = collect_key(runs, 'forgetting', key)
        if not vals:
            lines.append(f'  {label:<22}  {"нет данных":>42}')
            continue
        m, s = agg_stats(vals)
        lines.append(f'  {label:<22}  {fmt_signed(m, s):>42}')

    # T-тест для avg forgetting
    f_seq  = collect_key(runs, 'forgetting', 'sequential_avg')
    f_comb = collect_key(runs, 'forgetting', 'combined_avg')
    if f_seq and f_comb:
        t, p, sig = paired_ttest(f_seq, f_comb)
        delta = np.mean(f_comb) - np.mean(f_seq)
        lines.append(f'\n  T-тест Avg F (seq vs comb): Δ={delta*100:+.5f}%  {fmt_ttest(t, p, sig)}')

    # ─── Итог ─────────────────────────────────────────────────────────────────
    lines += [f'\n{"─"*80}', '  Seeds использованных прогонов:']
    seeds = [r.get('seed', r.get('run_id', '?')) for r in runs]
    lines.append(f'  {seeds}')
    lines.append(f'{"─"*80}')

    report = '\n'.join(lines)
    print('\n' + report)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding='utf-8')
    print(f'\n[OK] Сохранено: {out_path}')


if __name__ == '__main__':
    main()
