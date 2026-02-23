"""
Поиск и удаление дубликатов изображений во всех датасетах.

Использует multiprocessing для параллельного вычисления SHA-1 + pHash.
Результаты сохраняются в reports/duplicates/.

Запуск:
    python run_deduplication.py
    python run_deduplication.py --workers 8 --phash-threshold 5 --delete
"""

import argparse
import hashlib
import json
import sys

import numpy as np
from collections import defaultdict
from multiprocessing import Pool, cpu_count
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

# ─── Вспомогательные функции (top-level для multiprocessing) ─────────────────

def _process_image(args):
    """
    Обрабатывает одно изображение: вычисляет SHA-1 и pHash.
    Должна быть top-level функцией для multiprocessing на Windows.

    Args:
        args: (img_path: Path, dataset_name: str, dataset_root: Path)

    Returns:
        dict с полями path, dataset, class_name, sha1, phash, size_bytes
        или None при ошибке
    """
    img_path, dataset_name, dataset_root = args
    try:
        # SHA-1
        sha1_hash = hashlib.sha1()
        with open(img_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha1_hash.update(chunk)
        sha1 = sha1_hash.hexdigest()

        # pHash
        with Image.open(img_path) as img:
            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')
            phash = str(imagehash.phash(img))

        # Определяем класс по структуре папок
        parts = img_path.relative_to(dataset_root).parts
        if len(parts) >= 2 and parts[0] in ('train', 'test', 'val'):
            class_name = parts[1]
        elif len(parts) >= 1:
            class_name = parts[0]
        else:
            class_name = 'unknown'

        return {
            'path': str(img_path),
            'dataset': dataset_name,
            'class_name': class_name,
            'sha1': sha1,
            'phash': phash,
            'size_bytes': img_path.stat().st_size,
        }
    except Exception as e:
        print(f"\n[WARN] Ошибка при обработке {img_path}: {e}")
        return None


def scan_dataset_parallel(dataset_root: Path, dataset_name: str, num_workers: int):
    """
    Сканирует датасет параллельно, возвращает список dict-ов об изображениях.
    """
    extensions = {'.jpg', '.jpeg', '.png'}

    # Собираем файлы (set для исключения дубликатов путей на Windows)
    files_set = set()
    for ext in extensions:
        files_set.update(dataset_root.rglob(f'*{ext}'))
        files_set.update(dataset_root.rglob(f'*{ext.upper()}'))

    image_files = sorted(files_set)
    print(f"\n{'='*60}")
    print(f"Датасет: {dataset_name}")
    print(f"Путь: {dataset_root}")
    print(f"Файлов: {len(image_files)}")
    print(f"{'='*60}")

    args_list = [(p, dataset_name, dataset_root) for p in image_files]
    results = []

    with Pool(processes=num_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(_process_image, args_list, chunksize=32),
            total=len(args_list),
            desc=f"Хеширование {dataset_name}",
        ):
            if result is not None:
                results.append(result)

    return results


# ─── Поиск дубликатов ────────────────────────────────────────────────────────

def find_exact_duplicates(images):
    """SHA-1 точные дубликаты."""
    groups = defaultdict(list)
    for img in images:
        groups[img['sha1']].append(img)
    return {k: v for k, v in groups.items() if len(v) > 1}


def find_perceptual_duplicates(images, threshold: int, chunk_size: int = 500):
    """
    pHash визуально похожие — numpy векторизация + Union-Find.

    Вместо O(N²) Python-цикла:
    - XOR матрица вычисляется numpy чанками (chunk_size × N)
    - Popcount через uint8 lookup table (256 значений)
    - Группировка пар через Union-Find с path compression
    Память на чанк: ~chunk_size × N × 9 байт (uint64 + uint8×8)
    """
    phash_groups = defaultdict(list)
    for img in images:
        if img['phash'] != 'error':
            phash_groups[img['phash']].append(img)

    unique_hashes = list(phash_groups.keys())
    N = len(unique_hashes)
    if N == 0:
        return {}

    print(f"\nПоиск визуально похожих (порог={threshold}, numpy)...")
    print(f"Уникальных pHash: {N}, чанк: {chunk_size}")

    # Конвертируем hex → uint64
    hash_ints = np.array([int(h, 16) for h in unique_hashes], dtype=np.uint64)

    # Lookup table: popcount для каждого из 256 значений uint8
    popcount8 = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)

    # Union-Find (итеративный, с path compression)
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Обходим чанками: i_start..i_end vs все N
    for i_start in tqdm(range(0, N, chunk_size), desc="Сравнение pHash"):
        i_end = min(i_start + chunk_size, N)
        cs = i_end - i_start
        chunk = hash_ints[i_start:i_end]  # (cs,)

        # XOR: (cs, N) uint64
        xor = chunk[:, np.newaxis] ^ hash_ints[np.newaxis, :]

        # Popcount через uint8 lookup: (cs, N, 8) → (cs, N)
        xor_u8 = xor.view(np.uint8).reshape(cs, N, 8)
        distances = popcount8[xor_u8].sum(axis=-1)  # (cs, N), dtype int

        # Маска: расстояние <= threshold, исключая само-сравнение
        row_idx = np.arange(i_start, i_end)[:, np.newaxis]  # (cs, 1)
        col_idx = np.arange(N)[np.newaxis, :]                # (1, N)
        mask = (distances <= threshold) & (row_idx != col_idx)

        # Union для каждой найденной пары (global_i < j, чтобы не дублировать)
        for local_i, j in np.argwhere(mask):
            global_i = i_start + local_i
            if global_i < j:
                union(int(global_i), int(j))

    # Группируем индексы по корням Union-Find
    component_groups = defaultdict(list)
    for i in range(N):
        component_groups[find(i)].append(i)

    similar_groups = {}
    for root, members in component_groups.items():
        all_imgs = []
        for idx in members:
            all_imgs.extend(phash_groups[unique_hashes[idx]])
        if len(all_imgs) > 1:
            similar_groups[unique_hashes[root]] = all_imgs

    return similar_groups


def cross_dataset_stats(dup_groups):
    """Считает дубликаты между датасетами."""
    stats = defaultdict(int)
    for imgs in dup_groups.values():
        datasets = set(img['dataset'] for img in imgs)
        if len(datasets) > 1:
            key = ' <-> '.join(sorted(datasets))
            stats[key] += 1
    return dict(stats)


# ─── Сохранение отчётов ──────────────────────────────────────────────────────

def save_reports(all_images, exact_dups, perceptual_dups, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Все изображения
    pd.DataFrame(all_images).to_csv(
        output_dir / 'all_images_info.csv', index=False, encoding='utf-8-sig'
    )

    # Точные дубликаты
    if exact_dups:
        records = []
        for gid, (sha1, imgs) in enumerate(exact_dups.items(), 1):
            for img in imgs:
                records.append({'group_id': gid, 'sha1': sha1, **img})
        pd.DataFrame(records).to_csv(
            output_dir / 'exact_duplicates.csv', index=False, encoding='utf-8-sig'
        )
        print(f"[OK] exact_duplicates.csv ({len(records)} строк)")

    # Perceptual дубликаты
    if perceptual_dups:
        records = []
        for gid, (ph, imgs) in enumerate(perceptual_dups.items(), 1):
            for img in imgs:
                records.append({'group_id': gid, 'phash_key': ph, **img})
        pd.DataFrame(records).to_csv(
            output_dir / 'perceptual_duplicates.csv', index=False, encoding='utf-8-sig'
        )
        print(f"[OK] perceptual_duplicates.csv ({len(records)} строк)")

    # JSON-отчёт
    exact_count = sum(len(v) - 1 for v in exact_dups.values())
    perc_count = sum(len(v) - 1 for v in perceptual_dups.values())

    report = {
        'total_images': len(all_images),
        'exact_duplicates': exact_count,
        'perceptual_duplicates': perc_count,
        'cross_dataset': {
            'exact': cross_dataset_stats(exact_dups),
            'perceptual': cross_dataset_stats(perceptual_dups),
        },
        'exact_groups_count': len(exact_dups),
        'perceptual_groups_count': len(perceptual_dups),
    }

    with open(output_dir / 'duplicate_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # Текстовый summary
    with open(output_dir / 'summary.txt', 'w', encoding='utf-8') as f:
        f.write('='*60 + '\n')
        f.write('ОТЧЕТ ОБ АНАЛИЗЕ ДУБЛИКАТОВ\n')
        f.write('='*60 + '\n\n')
        f.write(f"Всего изображений: {report['total_images']}\n")
        f.write(f"Точных дубликатов (SHA-1): {exact_count} "
                f"в {len(exact_dups)} группах\n")
        f.write(f"Визуально похожих (pHash): {perc_count} "
                f"в {len(perceptual_dups)} группах\n\n")
        f.write('Дубликаты между датасетами (точные):\n')
        for k, v in report['cross_dataset']['exact'].items():
            f.write(f'  {k}: {v} групп\n')
        f.write('\nДубликаты между датасетами (визуально похожие):\n')
        for k, v in report['cross_dataset']['perceptual'].items():
            f.write(f'  {k}: {v} групп\n')

    print(f"[OK] Отчёты сохранены в: {output_dir}")
    return report


# ─── Удаление дубликатов ─────────────────────────────────────────────────────

def delete_duplicates(exact_dups, output_dir: Path):
    """
    Удаляет точные дубликаты: в каждой группе оставляет первый файл,
    остальные удаляет. Список удалённых сохраняется в deleted_files.txt.
    """
    deleted = []
    for sha1, imgs in exact_dups.items():
        # Сортируем для детерминированности: оставляем с наименьшим путём
        sorted_imgs = sorted(imgs, key=lambda x: x['path'])
        keep = sorted_imgs[0]
        to_delete = sorted_imgs[1:]
        for img in to_delete:
            p = Path(img['path'])
            try:
                p.unlink()
                deleted.append({'kept': keep['path'], 'deleted': img['path'],
                                'sha1': sha1})
                print(f"  Удалён: {p.name}  (оставлен: {Path(keep['path']).name})")
            except Exception as e:
                print(f"  [WARN] Не удалось удалить {p}: {e}")

    if deleted:
        pd.DataFrame(deleted).to_csv(
            output_dir / 'deleted_files.csv', index=False, encoding='utf-8-sig'
        )
        print(f"\n[OK] Удалено файлов: {len(deleted)}")
        print(f"[OK] Список удалённых: {output_dir / 'deleted_files.csv'}")
    else:
        print("\n[OK] Файлов для удаления не найдено.")

    return deleted


# ─── Точка входа ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Поиск дубликатов изображений')
    parser.add_argument('--workers', type=int, default=max(1, cpu_count() - 1),
                        help='Число процессов (default: cpu_count-1)')
    parser.add_argument('--phash-threshold', type=int, default=5,
                        help='Порог Хэмминга для pHash (default: 5)')
    parser.add_argument('--delete', action='store_true',
                        help='Удалить точные SHA-1 дубликаты после анализа')
    args = parser.parse_args()

    print('='*60)
    print('АНАЛИЗ ДУБЛИКАТОВ ДАТАСЕТОВ')
    print('='*60)
    print(f'Процессов: {args.workers}')
    print(f'pHash порог: {args.phash_threshold}')
    print(f'Удаление дубликатов: {"ДА" if args.delete else "НЕТ (только отчёт)"}')

    base = Path('c:/projects/tomato-ml-v2/src/data/raw')
    datasets = [
        (base / 'plantvillage',   'PlantVillage'),
        (base / 'plantdoc',       'PlantDoc'),
        (base / 'Tomato-Village', 'TomatoVillage'),
    ]

    all_images = []
    for dataset_path, dataset_name in datasets:
        if not dataset_path.exists():
            print(f'[WARN] Датасет не найден: {dataset_path}')
            continue
        images = scan_dataset_parallel(dataset_path, dataset_name, args.workers)
        all_images.extend(images)
        print(f'  -> Обработано: {len(images)} изображений')

    print(f'\nВсего изображений: {len(all_images)}')

    # Анализ дубликатов
    print('\n' + '='*60)
    print('ПОИСК ТОЧНЫХ ДУБЛИКАТОВ (SHA-1)')
    print('='*60)
    exact_dups = find_exact_duplicates(all_images)
    exact_count = sum(len(v) - 1 for v in exact_dups.values())
    print(f'Групп: {len(exact_dups)}, дублирующихся файлов: {exact_count}')

    print('\n' + '='*60)
    print('ПОИСК ВИЗУАЛЬНЫХ ДУБЛИКАТОВ (pHash)')
    print('='*60)
    perceptual_dups = find_perceptual_duplicates(all_images, args.phash_threshold)
    perc_count = sum(len(v) - 1 for v in perceptual_dups.values())
    print(f'Групп: {len(perceptual_dups)}, похожих файлов: {perc_count}')

    # Сохраняем отчёты
    output_dir = Path('reports/duplicates')
    report = save_reports(all_images, exact_dups, perceptual_dups, output_dir)

    # Итог
    print('\n' + '='*60)
    print('ИТОГ')
    print('='*60)
    print(f"Всего изображений:           {report['total_images']}")
    print(f"Точных дубликатов:           {report['exact_duplicates']}")
    print(f"Визуально похожих:           {report['perceptual_duplicates']}")
    for pair, cnt in report['cross_dataset']['exact'].items():
        print(f"  Между датасетами [{pair}]: {cnt} групп")

    # Удаление (только если явно передан --delete)
    if args.delete:
        if exact_dups:
            print('\n' + '='*60)
            print('УДАЛЕНИЕ ТОЧНЫХ ДУБЛИКАТОВ')
            print('='*60)
            delete_duplicates(exact_dups, output_dir)
        else:
            print('\n[OK] Точных дубликатов нет — удалять нечего.')
    else:
        if exact_count > 0:
            print(f'\n[INFO] Найдено {exact_count} точных дубликатов.')
            print('[INFO] Запусти с --delete для их автоматического удаления.')

    print('\n' + '='*60)
    print('ГОТОВО')
    print('='*60)


if __name__ == '__main__':
    main()
