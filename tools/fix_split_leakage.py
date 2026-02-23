"""
Исправляет утечку данных между сплитами TomatoVillage.

Логика (вариант B):
- Читает perceptual_duplicates.csv
- Для каждой группы определяет, в каких сплитах (train/val/test) лежат изображения
- Если группа пересекает сплиты → оставляет ОДНО изображение в train,
  удаляет остальные из val/test (и дубликаты из train, если их несколько)
- Внутри-сплитовые дубликаты НЕ трогает

Запуск (сначала только отчёт):
    python fix_split_leakage.py

С удалением:
    python fix_split_leakage.py --delete
"""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd


TV_ROOT = Path('src/data/raw/Tomato-Village')
SPLITS = {'train', 'val', 'test'}


def get_split(path_str: str) -> str:
    """Определяет сплит по пути файла."""
    parts = Path(path_str).parts
    for part in parts:
        if part in SPLITS:
            return part
    return 'unknown'


def analyze(df: pd.DataFrame):
    """
    Анализирует группы TV-дубликатов.
    Возвращает:
        cross_split_groups  — группы, пересекающие сплиты
        within_split_groups — группы внутри одного сплита
    """
    tv_df = df[df['dataset'] == 'TomatoVillage'].copy()
    tv_df['split'] = tv_df['path'].apply(get_split)

    cross_split = []
    within_split = []

    for gid, grp in tv_df.groupby('group_id'):
        splits_in_group = set(grp['split'].unique())
        if len(splits_in_group) > 1:
            cross_split.append((gid, grp))
        else:
            within_split.append((gid, grp))

    return cross_split, within_split


def plan_deletions(cross_split_groups):
    """
    Для каждой cross-split группы планирует удаление:
    - Оставляет ровно одно изображение из train (если есть train-образцы)
    - Если train-образцов нет — оставляет одно из val
    - Всё остальное помечает на удаление

    Returns:
        to_delete: list[str] — пути для удаления
        to_keep:   list[str] — пути, которые остаются
    """
    to_delete = []
    to_keep = []

    for gid, grp in cross_split_groups:
        paths_by_split = defaultdict(list)
        for _, row in grp.iterrows():
            paths_by_split[row['split']].append(row['path'])

        # Приоритет: train > val > test
        keep_path = None
        for split in ('train', 'val', 'test'):
            if paths_by_split[split]:
                keep_path = sorted(paths_by_split[split])[0]
                break

        for split, paths in paths_by_split.items():
            for p in paths:
                if p == keep_path:
                    to_keep.append({'group_id': gid, 'split': split,
                                    'path': p, 'action': 'keep'})
                else:
                    to_delete.append({'group_id': gid, 'split': split,
                                      'path': p, 'action': 'delete'})

    return to_delete, to_keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='reports/duplicates/perceptual_duplicates.csv')
    parser.add_argument('--delete', action='store_true',
                        help='Удалить файлы (без флага — только отчёт)')
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    print('=' * 60)
    print('АНАЛИЗ УТЕЧКИ МЕЖДУ СПЛИТАМИ (TomatoVillage)')
    print('=' * 60)

    cross_split_groups, within_split_groups = analyze(df)

    print(f'\nВсего TV-групп похожих изображений: '
          f'{len(cross_split_groups) + len(within_split_groups)}')
    print(f'  Пересекают сплиты (проблемные): {len(cross_split_groups)}')
    print(f'  Внутри одного сплита (ок):       {len(within_split_groups)}')

    if not cross_split_groups:
        print('\n[OK] Утечки между сплитами нет. Удалять нечего.')
        return

    # Детальная статистика по парам сплитов
    pair_counts = defaultdict(int)
    for gid, grp in cross_split_groups:
        splits = sorted(set(grp['split'].unique()))
        pair_counts[' + '.join(splits)] += 1

    print('\nПары сплитов в проблемных группах:')
    for pair, cnt in sorted(pair_counts.items(), key=lambda x: -x[1]):
        print(f'  {pair}: {cnt} групп')

    to_delete, to_keep = plan_deletions(cross_split_groups)

    print(f'\nПлан:')
    print(f'  Оставить: {len(to_keep)} изображений')
    print(f'  Удалить:  {len(to_delete)} изображений')

    # Куда идут удаления
    del_by_split = defaultdict(int)
    for item in to_delete:
        del_by_split[item['split']] += 1
    print('  Удаления по сплитам:')
    for split, cnt in sorted(del_by_split.items()):
        print(f'    {split}: {cnt}')

    # Сохраняем план
    report_dir = Path('reports/duplicates')
    report_dir.mkdir(parents=True, exist_ok=True)

    plan_df = pd.DataFrame(to_keep + to_delete).sort_values(['group_id', 'action'])
    plan_df.to_csv(report_dir / 'split_leakage_plan.csv', index=False, encoding='utf-8-sig')
    print(f'\n[OK] План сохранён: reports/duplicates/split_leakage_plan.csv')

    if not args.delete:
        print('\n[INFO] Запусти с --delete для применения изменений.')
        return

    # Удаление
    print('\n' + '=' * 60)
    print('УДАЛЕНИЕ')
    print('=' * 60)

    deleted, errors = 0, 0
    for item in to_delete:
        p = Path(item['path'])
        try:
            p.unlink()
            deleted += 1
        except Exception as e:
            print(f'  [WARN] {p.name}: {e}')
            errors += 1

    print(f'\n[OK] Удалено: {deleted} файлов')
    if errors:
        print(f'[WARN] Ошибок: {errors}')

    # Итог по датасету
    tv_root = Path('src/data/raw/Tomato-Village')
    for split in ('train', 'val', 'test'):
        count = sum(1 for f in (tv_root / split).rglob('*') if f.is_file())
        print(f'  {split}: {count} файлов осталось')

    print('\n[OK] Готово. Split leakage устранена.')


if __name__ == '__main__':
    main()
