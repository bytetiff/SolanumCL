"""
Forgetting Metrics для continual learning эксперимента.

Метрики (по Lopez-Paz & Ranzato, 2017):

  Backward Transfer (BWT):
    BWT = 1/(T-1) * Σ_{i=1}^{T-1} (R_{T,i} − R_{i,i})
    Отрицательный BWT = catastrophic forgetting.
    Положительный BWT = positive backward transfer.

  Forgetting Measure (F):
    F_i = max_{j ∈ {1..T-1}} R_{j,i} − R_{T,i}
    Avg F = среднее по всем предыдущим задачам.
    Положительное F = забывание. Отрицательное = улучшение.

Задачи:
  Task 0 = PlantVillage (PV)   — Stage 1
  Task 1 = PlantDoc (PD)       — Stage 2
  Task 2 = TomatoVillage (TV)  — Stage 3

Сравниваются две стратегии Stage 3:
  A) Sequential (PV→PD→TV)    — Stage 3 TV-only
  B) Combined  (PV→PD→PV+PD+TV) — Stage 3 Combined

Запуск:
    python compute_forgetting_metrics.py               # одиночный прогон
    python compute_forgetting_metrics.py --run-id 01   # прогон из run_all_experiments
"""

import json
import re
from pathlib import Path


# ─── Парсинг accuracy из classification_report ────────────────────────────────

def parse_accuracy(report_path: str | Path) -> float:
    """
    Читает строку 'accuracy' из classification_report.
    Поддерживает два формата:
      1. Стандартный:     'accuracy   0.99709   2404'  → берём parts[1]
      2. micro avg (renamed): 'accuracy   0.95071   0.94676   0.94873   2404'
         → берём parts[2] (recall micro avg == accuracy при labels= фильтрации)
    """
    text = Path(report_path).read_text(encoding='utf-8')
    for line in text.splitlines():
        if re.search(r'\baccuracy\b', line):
            parts = line.split()
            if len(parts) == 3:
                return float(parts[1])   # стандартный формат
            elif len(parts) == 5:
                return float(parts[2])   # micro avg recall
    raise ValueError(f'accuracy не найдена в {report_path}')


# ─── Пути к отчётам ──────────────────────────────────────────────────────────

# Отчёты для одиночного (базового) прогона
BASE = Path('reports/confusion_matrices')

REPORTS_SINGLE = {
    'stage1_pv':   BASE / 'stage1'              / 'classification_report_test_plantvillage.txt',
    'stage2pd_pv': BASE / 'stage2_on_pv'        / 'classification_report_pv_via_stage2pd.txt',
    'stage2pd_pd': BASE / 'stage2'              / 'classification_report_val_plantdoc.txt',
    'stage3_pv':   BASE / 'stage3_on_pv'        / 'classification_report_pv_via_stage3.txt',
    'stage3_pd':   BASE / 'stage3_on_pd'        / 'classification_report_pd_via_stage3.txt',
    'stage3_tv':   BASE / 'stage3_tv_only'      / 'classification_report_tv_only.txt',
    'stage3c_pv':  BASE / 'stage3c_on_pv'       / 'classification_report_pv_via_stage3c.txt',
    'stage3c_pd':  BASE / 'stage3c_on_pd'       / 'classification_report_pd_via_stage3c.txt',
    'stage3c_tv':  BASE / 'stage3c_on_tv'       / 'classification_report_tv_via_stage3c.txt',
}

# Отчёты для прогона по run-id (из evaluate_all.py)
def reports_for_run(run_id: str) -> dict:
    base = Path(f'reports/runs/run_{run_id}/confusion_matrices')
    return {
        'stage1_pv':   base / 'stage1'       / 'report_stage1_pv.txt',
        'stage2pd_pv': base / 'stage2_on_pv' / 'report_stage2pd_pv.txt',
        'stage2pd_pd': base / 'stage2_on_pd' / 'report_stage2pd_pd.txt',
        'stage3_pv':   base / 'stage3_on_pv' / 'report_stage3_pv.txt',
        'stage3_pd':   base / 'stage3_on_pd' / 'report_stage3_pd.txt',
        'stage3_tv':   base / 'stage3_on_tv' / 'report_stage3_tv.txt',
        'stage3c_pv':  base / 'stage3c_on_pv'/ 'report_stage3c_pv.txt',
        'stage3c_pd':  base / 'stage3c_on_pd'/ 'report_stage3c_pd.txt',
        'stage3c_tv':  base / 'stage3c_on_tv'/ 'report_stage3c_tv.txt',
    }


# ─── Загрузка accuracy ────────────────────────────────────────────────────────

def load_all(reports: dict) -> dict:
    """Загружает accuracy из metrics.json (если есть) или из txt-отчётов."""
    # Пробуем сначала прочитать из metrics.json (быстрее)
    acc = {}
    for key, path in reports.items():
        acc[key] = parse_accuracy(path)
        print(f'  [{key:15s}]  accuracy = {acc[key]*100:.5f}%')
    return acc


def load_from_metrics_json(run_id: str) -> dict:
    """Читает accuracy из metrics.json, сохранённого evaluate_all.py."""
    path = Path(f'reports/runs/run_{run_id}/metrics.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    acc  = data['accuracy']
    for key, val in acc.items():
        print(f'  [{key:15s}]  accuracy = {val*100:.5f}%')
    return acc


# ─── Матрица R ────────────────────────────────────────────────────────────────

def build_R_matrix(acc: dict) -> dict:
    """
    R[после_этапа][задача] = accuracy

    Sequential chain: Stage1(PV) → Stage2-PD(PD) → Stage3-TV(TV)
    Combined  chain:  Stage1(PV) → Stage2-PD(PD) → Stage3c(PV+PD+TV)
    """
    # Оба варианта Stage 3 стартуют из Stage 2 PD-only,
    # поэтому R_{1,PV} и R_{2,PD} одинаковы для обеих цепочек.
    R = {
        'after_stage1':    {'PV': acc['stage1_pv'],   'PD': None,              'TV': None},
        'after_stage2':    {'PV': acc['stage2pd_pv'], 'PD': acc['stage2pd_pd'], 'TV': None},
        # Sequential (TV-only)
        'after_stage3_seq': {'PV': acc['stage3_pv'],  'PD': acc['stage3_pd'],   'TV': acc['stage3_tv']},
        # Combined
        'after_stage3_comb': {'PV': acc['stage3c_pv'], 'PD': acc['stage3c_pd'], 'TV': acc['stage3c_tv']},
    }
    return R


# ─── BWT ─────────────────────────────────────────────────────────────────────

def backward_transfer(R_final: dict, R_at_task: dict) -> float:
    """
    BWT = 1/(T-1) * Σ_{i} (R_final[task_i] − R_at_task[task_i])
    где суммирование по всем предыдущим задачам (не по финальной).
    """
    diffs = []
    for task in ('PV', 'PD'):   # TV — финальная задача для seq; не входит в BWT
        if R_final[task] is not None and R_at_task[task] is not None:
            diffs.append(R_final[task] - R_at_task[task])
    return sum(diffs) / len(diffs)


# ─── Forgetting Measure ───────────────────────────────────────────────────────

def forgetting_measure(R_final: dict, R_history: list[dict]) -> dict:
    """
    F_i = max_{j < T} R_{j,i} − R_final_i
    R_history — список матриц R по всем промежуточным этапам до финального.
    Возвращает dict {task: forgetting_value}.
    """
    F = {}
    for task in ('PV', 'PD'):
        best_before = max(
            r[task] for r in R_history if r[task] is not None
        )
        F[task] = best_before - R_final[task]
    return F


# ─── Форматирование ───────────────────────────────────────────────────────────

def pct(v: float) -> str:
    sign = '+' if v >= 0 else ''
    return f'{sign}{v*100:.5f}%'


def fmt(v: float | None) -> str:
    if v is None:
        return '   —     '
    return f'{v*100:.5f}%'


# ─── Главная функция ─────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Forgetting Metrics')
    parser.add_argument('--run-id', default=None,
                        help='ID прогона (напр. "01"). Если не указан — одиночный прогон.')
    args = parser.parse_args()

    print('=' * 60)
    print('  Загрузка accuracy из classification reports...')
    print('=' * 60)

    if args.run_id:
        # Сначала пробуем metrics.json (быстро), иначе парсим txt
        json_path = Path(f'reports/runs/run_{args.run_id}/metrics.json')
        if json_path.exists():
            acc = load_from_metrics_json(args.run_id)
        else:
            acc = load_all(reports_for_run(args.run_id))
        out_dir = Path(f'reports/runs/run_{args.run_id}')
    else:
        acc = load_all(REPORTS_SINGLE)
        out_dir = Path('reports')

    R = build_R_matrix(acc)

    # ── Матрица производительности ────────────────────────────────────────────
    header = f"\n{'Этап':<28} {'PV':>8} {'PD':>8} {'TV':>8}"
    sep    = '-' * 56

    rows = [
        ('Stage 1  (PV only)',          R['after_stage1']),
        ('Stage 2  (PV→PD)',            R['after_stage2']),
        ('Stage 3  (PV→PD→TV) seq.',    R['after_stage3_seq']),
        ('Stage 3c (PV→PD→PV+PD+TV)',   R['after_stage3_comb']),
    ]

    perf_block = [header, sep]
    for name, r in rows:
        perf_block.append(
            f"{name:<28} {fmt(r['PV']):>8} {fmt(r['PD']):>8} {fmt(r['TV']):>8}"
        )
    perf_block.append(sep)

    # ── BWT ───────────────────────────────────────────────────────────────────
    # R_{i,i}: лучший результат сразу после обучения на задаче i
    R_at_task = {'PV': acc['stage1_pv'], 'PD': acc['stage2pd_pd']}

    bwt_seq  = backward_transfer(R['after_stage3_seq'],  R_at_task)
    bwt_comb = backward_transfer(R['after_stage3_comb'], R_at_task)

    bwt_block = [
        f"\n{'BWT (Backward Transfer)':-^56}",
        f"  Формула: BWT = 1/(T-1) * Σ (R_final_i − R_ii)",
        f"  Отрицательный = forgetting, Положительный = positive transfer",
        f"",
        f"  Sequential  (Stage 3 TV-only):  BWT = {pct(bwt_seq):>9}",
        f"  Combined    (Stage 3 Combined): BWT = {pct(bwt_comb):>9}",
    ]

    # ── Forgetting Measure ────────────────────────────────────────────────────
    history_before_stage3 = [R['after_stage1'], R['after_stage2']]

    F_seq  = forgetting_measure(R['after_stage3_seq'],  history_before_stage3)
    F_comb = forgetting_measure(R['after_stage3_comb'], history_before_stage3)

    avg_F_seq  = sum(F_seq.values())  / len(F_seq)
    avg_F_comb = sum(F_comb.values()) / len(F_comb)

    f_block = [
        f"\n{'Forgetting Measure (F)':-^56}",
        f"  Формула: F_i = max_j(R_ji) − R_final_i",
        f"  Положительное = забывание, Отрицательное = улучшение",
        f"",
        f"  {'Задача':<6}  {'Sequential':>12}  {'Combined':>12}",
        f"  {'-'*36}",
        f"  {'PV':<6}  {pct(F_seq['PV']):>12}  {pct(F_comb['PV']):>12}",
        f"  {'PD':<6}  {pct(F_seq['PD']):>12}  {pct(F_comb['PD']):>12}",
        f"  {'-'*36}",
        f"  {'Avg F':<6}  {pct(avg_F_seq):>12}  {pct(avg_F_comb):>12}",
    ]

    # ── Итог ──────────────────────────────────────────────────────────────────
    summary_block = [
        f"\n{'Итог':-^56}",
        f"  Sequential: BWT={pct(bwt_seq)}, Avg Forgetting={pct(avg_F_seq)}",
        f"  Combined:   BWT={pct(bwt_comb)}, Avg Forgetting={pct(avg_F_comb)}",
    ]

    # ── Вывод и сохранение ────────────────────────────────────────────────────
    output_lines = perf_block + bwt_block + f_block + summary_block
    report_text  = '\n'.join(output_lines)

    print(report_text)

    out_path = out_dir / 'forgetting_metrics.txt'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding='utf-8')
    print(f'\n[OK] Сохранено: {out_path}')

    # ── Дозапись BWT/F в metrics.json (для агрегации по прогонам) ────────────
    if args.run_id:
        json_path = out_dir / 'metrics.json'
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding='utf-8'))
        else:
            data = {'run_id': args.run_id, 'accuracy': acc}
        data['bwt'] = {
            'sequential': bwt_seq,
            'combined':   bwt_comb,
        }
        data['forgetting'] = {
            'sequential_pv':  F_seq['PV'],
            'sequential_pd':  F_seq['PD'],
            'sequential_avg': avg_F_seq,
            'combined_pv':    F_comb['PV'],
            'combined_pd':    F_comb['PD'],
            'combined_avg':   avg_F_comb,
        }
        json_path.write_text(json.dumps(data, indent=2), encoding='utf-8')
        print(f'[OK] BWT/F добавлены в: {json_path}')


if __name__ == '__main__':
    main()
