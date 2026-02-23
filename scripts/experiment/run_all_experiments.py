"""
Запуск 10 прогонов эксперимента последовательно.

Каждый прогон: train stage1 → stage2 → stage2c → stage3 → stage3c → eval → metrics.

Запуск (из корня проекта):
    python scripts/experiment/run_all_experiments.py                    # 10 прогонов, без GradCAM
    python scripts/experiment/run_all_experiments.py --num-runs 3       # 3 прогона для проверки
    python scripts/experiment/run_all_experiments.py --with-gradcam     # включить GradCAM (медленно)
    python scripts/experiment/run_all_experiments.py --start-from 4     # продолжить с прогона 04
"""

import argparse
import subprocess
import sys
from pathlib import Path


SEEDS = [42, 123, 456, 789, 1000, 1234, 2024, 2025, 9999, 31415]


def main():
    parser = argparse.ArgumentParser(description='Запуск N прогонов эксперимента')
    parser.add_argument('--num-runs',    type=int, default=10,
                        help='Количество прогонов (default: 10)')
    parser.add_argument('--start-from',  type=int, default=1,
                        help='Начать с прогона N (default: 1, для продолжения после сбоя)')
    parser.add_argument('--with-gradcam', action='store_true',
                        help='Запускать GradCAM (очень медленно, ~1ч на прогон)')
    parser.add_argument('--skip-training', action='store_true',
                        help='Только оценка (если чекпоинты уже существуют)')
    args = parser.parse_args()

    py      = sys.executable
    n_runs  = args.num_runs
    seeds   = SEEDS[:n_runs]

    print(f'{"="*60}')
    print(f'  Запуск {n_runs} прогонов')
    print(f'  Seeds: {seeds}')
    print(f'  GradCAM: {"да" if args.with_gradcam else "нет (--with-gradcam для включения)"}')
    print(f'{"="*60}\n')

    failed = []

    for i, seed in enumerate(seeds, start=1):
        if i < args.start_from:
            print(f'  [skip] Прогон {i:02d} (start-from={args.start_from})')
            continue

        run_id = f'{i:02d}'
        print(f'\n{"#"*60}')
        print(f'  Прогон {i}/{n_runs}  run_id={run_id}  seed={seed}')
        print(f'{"#"*60}')

        cmd = [py, 'scripts/experiment/run_experiment.py', '--run-id', run_id, '--seed', str(seed)]
        if args.with_gradcam:
            pass   # GradCAM включён по умолчанию в run_experiment.py
        else:
            cmd.append('--skip-gradcam')
        if args.skip_training:
            cmd.append('--skip-training')

        result = subprocess.run(cmd, check=False)

        if result.returncode != 0:
            print(f'\n[ERROR] Прогон {run_id} завершился с ошибкой (код {result.returncode})')
            failed.append(run_id)
        else:
            print(f'\n[OK] Прогон {run_id} завершён.')

    # ── Агрегация после всех прогонов ─────────────────────────────────────────
    completed = n_runs - len(failed)
    print(f'\n{"="*60}')
    print(f'  Завершено прогонов: {completed}/{n_runs}')
    if failed:
        print(f'  Провалились:       {failed}')
    print(f'{"="*60}')

    if completed > 0:
        print('\nЗапуск агрегации метрик...')
        agg_result = subprocess.run(
            [py, 'scripts/metrics/aggregate_metrics.py'], check=False)
        if agg_result.returncode == 0:
            print('[OK] Агрегация завершена. Результат: reports/aggregate_metrics.txt')
        else:
            print('[ERROR] Агрегация завершилась с ошибкой.')

    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
