"""
Оркестратор одного полного прогона эксперимента.

Запускает все 5 этапов обучения + оценку + forgetting metrics для одного run_id/seed.

Структура артефактов:
  checkpoints/runs/run_<id>/stage1/
  checkpoints/runs/run_<id>/stage2/
  checkpoints/runs/run_<id>/stage2_combined/
  checkpoints/runs/run_<id>/stage3/
  checkpoints/runs/run_<id>/stage3_combined/
  reports/runs/run_<id>/...

Запуск (из корня проекта):
    python scripts/experiment/run_experiment.py --run-id 01 --seed 42
    python scripts/experiment/run_experiment.py --run-id 02 --seed 123 --skip-gradcam
"""

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml


# ─── Загрузка базовых конфигов ────────────────────────────────────────────────

BASE_CONFIGS = {
    'stage1':    'configs/stage1_plantvillage.yaml',
    'stage2':    'configs/stage2_plantdoc.yaml',
    'stage2c':   'configs/stage2_combined.yaml',
    'stage3':    'configs/stage3_tomatovillage.yaml',
    'stage3c':   'configs/stage3_combined.yaml',
}


def load_yaml(path: str) -> dict:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml(cfg: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False)


# ─── Генерация per-run конфигов ───────────────────────────────────────────────

def make_run_configs(run_id: str, seed: int) -> dict[str, Path]:
    """
    Генерирует YAML-конфиги для каждого этапа с run-специфичными путями.
    Возвращает dict {stage_key: path_to_temp_config}.
    """
    ckpt_base   = f'checkpoints/runs/run_{run_id}'
    report_base = f'reports/runs/run_{run_id}'
    log_base    = f'logs/runs/run_{run_id}'

    # Пути к лучшим чекпоинтам каждого этапа
    stage1_ckpt = f'{ckpt_base}/stage1/stage1_plantvillage_best.pth'
    stage2_ckpt = f'{ckpt_base}/stage2/stage2_plantdoc_best.pth'

    overrides = {
        'stage1': {
            'seed': seed,
            'checkpoints.save_dir':              f'{ckpt_base}/stage1',
            'logging.tensorboard_dir':           f'{log_base}/tensorboard/stage1',
            'logging.csv_log_path':              f'{log_base}/csv/stage1_training.csv',
            'metrics.confusion_matrix_dir':      f'{report_base}/confusion_matrices/stage1',
        },
        'stage2': {
            'seed': seed,
            'model.pretrained_checkpoint':       stage1_ckpt,
            'checkpoints.save_dir':              f'{ckpt_base}/stage2',
            'logging.tensorboard_dir':           f'{log_base}/tensorboard/stage2',
            'logging.csv_log_path':              f'{log_base}/csv/stage2_training.csv',
            'metrics.confusion_matrix_dir':      f'{report_base}/confusion_matrices/stage2',
        },
        'stage2c': {
            'seed': seed,
            'model.pretrained_checkpoint':       stage1_ckpt,
            'checkpoints.save_dir':              f'{ckpt_base}/stage2_combined',
            'logging.tensorboard_dir':           f'{log_base}/tensorboard/stage2_combined',
            'logging.csv_log_path':              f'{log_base}/csv/stage2_combined_training.csv',
            'metrics.confusion_matrix_dir':      f'{report_base}/confusion_matrices/stage2_combined',
        },
        'stage3': {
            'seed': seed,
            'model.pretrained_checkpoint':       stage2_ckpt,
            'checkpoints.save_dir':              f'{ckpt_base}/stage3',
            'logging.tensorboard_dir':           f'{log_base}/tensorboard/stage3',
            'logging.csv_log_path':              f'{log_base}/csv/stage3_training.csv',
            'metrics.confusion_matrix_dir':      f'{report_base}/confusion_matrices/stage3',
        },
        'stage3c': {
            'seed': seed,
            'model.pretrained_checkpoint':       stage2_ckpt,
            'checkpoints.save_dir':              f'{ckpt_base}/stage3_combined',
            'logging.tensorboard_dir':           f'{log_base}/tensorboard/stage3_combined',
            'logging.csv_log_path':              f'{log_base}/csv/stage3_combined_training.csv',
            'metrics.confusion_matrix_dir':      f'{report_base}/confusion_matrices/stage3_combined',
        },
    }

    temp_dir = Path('configs/runs')
    temp_dir.mkdir(parents=True, exist_ok=True)

    result = {}
    for stage_key, stage_overrides in overrides.items():
        base_cfg = load_yaml(BASE_CONFIGS[stage_key])
        cfg = apply_overrides(base_cfg, stage_overrides)
        out_path = temp_dir / f'run_{run_id}_{stage_key}.yaml'
        save_yaml(cfg, out_path)
        result[stage_key] = out_path
        print(f'  [config] {out_path}')

    return result


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Применяет dot-notation переопределения к конфигу."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        parts = key.split('.')
        node = cfg
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg


# ─── Запуск подпроцесса ───────────────────────────────────────────────────────

def run(cmd: list[str], step: str) -> None:
    print(f'\n{"="*60}')
    print(f'  STEP: {step}')
    print(f'  CMD:  {" ".join(cmd)}')
    print('=' * 60)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print(f'[ERROR] Step "{step}" завершился с кодом {result.returncode}')
        sys.exit(result.returncode)


# ─── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Оркестратор одного прогона эксперимента')
    parser.add_argument('--run-id',     required=True, help='Идентификатор прогона (напр. "01")')
    parser.add_argument('--seed',       required=True, type=int, help='Random seed')
    parser.add_argument('--skip-gradcam', action='store_true', help='Не запускать GradCAM (медленно)')
    parser.add_argument('--skip-training', action='store_true',
                        help='Пропустить обучение (только оценка, если чекпоинты уже есть)')
    args = parser.parse_args()

    py = sys.executable
    run_id = args.run_id
    seed   = args.seed

    print(f'\n{"#"*60}')
    print(f'  Прогон run_id={run_id}  seed={seed}')
    print(f'{"#"*60}')

    # ── Генерация конфигов ────────────────────────────────────────────────────
    print('\n[1/7] Генерация конфигов...')
    configs = make_run_configs(run_id, seed)

    if not args.skip_training:
        # ── Обучение ─────────────────────────────────────────────────────────
        run([py, 'scripts/train/train_stage1.py',          '--config', str(configs['stage1'])],
            f'Stage 1: PlantVillage (run={run_id})')

        run([py, 'scripts/train/train_stage2.py',          '--config', str(configs['stage2'])],
            f'Stage 2: PlantDoc sequential (run={run_id})')

        run([py, 'scripts/train/train_stage2_combined.py', '--config', str(configs['stage2c'])],
            f'Stage 2 Combined: PV+PD (run={run_id})')

        run([py, 'scripts/train/train_stage3.py',          '--config', str(configs['stage3'])],
            f'Stage 3: TomatoVillage sequential (run={run_id})')

        run([py, 'scripts/train/train_stage3_combined.py', '--config', str(configs['stage3c'])],
            f'Stage 3 Combined: PV+PD+TV (run={run_id})')

    # ── Оценка ───────────────────────────────────────────────────────────────
    run([py, 'scripts/experiment/evaluate_all.py', '--run-id', run_id],
        f'Все оценки (run={run_id})')

    # ── Forgetting metrics ────────────────────────────────────────────────────
    run([py, 'scripts/metrics/compute_forgetting_metrics.py', '--run-id', run_id],
        f'Forgetting metrics (run={run_id})')

    # ── GradCAM (опционально) ─────────────────────────────────────────────────
    if not args.skip_gradcam:
        run([py, 'scripts/gradcam/generate_all_gradcam.py', '--run-id', run_id],
            f'GradCAM (run={run_id})')

    print(f'\n{"#"*60}')
    print(f'  Прогон run_id={run_id} завершён успешно.')
    print(f'  Артефакты: checkpoints/runs/run_{run_id}/')
    print(f'             reports/runs/run_{run_id}/')
    print(f'{"#"*60}\n')


if __name__ == '__main__':
    main()
