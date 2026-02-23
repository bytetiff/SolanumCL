"""
Модуль для обнаружения дубликатов изображений в датасетах.

Использует два метода:
1. SHA-1 хеш - для точных побайтовых дубликатов
2. Perceptual Hash (pHash) - для визуально похожих изображений

Author: Senior CV Engineer
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Set
from collections import defaultdict
from dataclasses import dataclass, asdict

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm


@dataclass
class ImageInfo:
    """Информация об изображении"""
    path: str
    dataset: str
    class_name: str
    sha1: str
    phash: str
    size_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DuplicateReport:
    """Отчет о дубликатах"""
    total_images: int
    exact_duplicates: int
    perceptual_duplicates: int
    duplicate_groups_exact: List[List[str]]
    duplicate_groups_perceptual: List[List[str]]
    cross_dataset_duplicates: Dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)


class DuplicateDetector:
    """
    Детектор дубликатов изображений.

    Использует SHA-1 для точных дубликатов и pHash для визуально похожих.
    """

    def __init__(self, phash_threshold: int = 5):
        """
        Args:
            phash_threshold: Порог расстояния Хэмминга для pHash (0-64).
                            Меньше = более строгое совпадение.
                            Рекомендуется: 5-10 для похожих изображений.
        """
        self.phash_threshold = phash_threshold
        self.images_info: List[ImageInfo] = []

    def compute_sha1(self, image_path: Path) -> str:
        """Вычисляет SHA-1 хеш файла"""
        sha1_hash = hashlib.sha1()
        with open(image_path, 'rb') as f:
            # Читаем файл блоками для эффективности с большими файлами
            for chunk in iter(lambda: f.read(8192), b''):
                sha1_hash.update(chunk)
        return sha1_hash.hexdigest()

    def compute_phash(self, image_path: Path) -> str:
        """Вычисляет perceptual hash изображения"""
        try:
            with Image.open(image_path) as img:
                # Конвертируем в RGB если необходимо
                if img.mode not in ('RGB', 'L'):
                    img = img.convert('RGB')
                # Вычисляем pHash
                phash = imagehash.phash(img)
                return str(phash)
        except Exception as e:
            print(f"Ошибка при обработке {image_path}: {e}")
            return "error"

    def scan_dataset(
        self,
        dataset_path: Path,
        dataset_name: str,
        extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    ) -> List[ImageInfo]:
        """
        Сканирует датасет и вычисляет хеши для всех изображений.

        Args:
            dataset_path: Путь к корню датасета
            dataset_name: Название датасета (PlantVillage, PlantDoc, TomatoVillage)
            extensions: Поддерживаемые расширения файлов

        Returns:
            Список информации об изображениях
        """
        images = []

        # Находим все изображения рекурсивно
        # Используем set() для автоматического удаления дубликатов путей
        # (на Windows файловая система case-insensitive, поэтому *.jpg и *.JPG найдут одни и те же файлы)
        image_files_set = set()
        for ext in extensions:
            image_files_set.update(dataset_path.rglob(f'*{ext}'))
        image_files = list(image_files_set)

        print(f"\n{'='*60}")
        print(f"Сканирование датасета: {dataset_name}")
        print(f"Путь: {dataset_path}")
        print(f"Найдено файлов: {len(image_files)}")
        print(f"{'='*60}")

        for img_path in tqdm(image_files, desc=f"Обработка {dataset_name}"):
            try:
                # Определяем класс по структуре папок
                # Предполагается структура: dataset/[train|test|val]/class_name/image.jpg
                parts = img_path.relative_to(dataset_path).parts
                if len(parts) >= 2:
                    # Если есть train/test/val
                    if parts[0] in ('train', 'test', 'val'):
                        class_name = parts[1] if len(parts) > 1 else 'unknown'
                    else:
                        class_name = parts[0]
                else:
                    class_name = 'unknown'

                # Вычисляем хеши
                sha1 = self.compute_sha1(img_path)
                phash = self.compute_phash(img_path)
                size = img_path.stat().st_size

                img_info = ImageInfo(
                    path=str(img_path),
                    dataset=dataset_name,
                    class_name=class_name,
                    sha1=sha1,
                    phash=phash,
                    size_bytes=size
                )
                images.append(img_info)

            except Exception as e:
                print(f"Ошибка при обработке {img_path}: {e}")
                continue

        return images

    def find_exact_duplicates(self) -> Dict[str, List[ImageInfo]]:
        """
        Находит точные дубликаты по SHA-1 хешу.

        Returns:
            Словарь {sha1_hash: [список дубликатов]}
        """
        sha1_groups = defaultdict(list)

        for img_info in self.images_info:
            sha1_groups[img_info.sha1].append(img_info)

        # Оставляем только группы с дубликатами (>1 изображения)
        duplicates = {
            sha1: imgs for sha1, imgs in sha1_groups.items()
            if len(imgs) > 1
        }

        return duplicates

    def find_perceptual_duplicates(self) -> Dict[str, List[ImageInfo]]:
        """
        Находит визуально похожие изображения по pHash.

        Returns:
            Словарь {phash: [список похожих изображений]}
        """
        phash_groups = defaultdict(list)

        # Группируем по точному pHash
        for img_info in self.images_info:
            if img_info.phash != "error":
                phash_groups[img_info.phash].append(img_info)

        # Ищем похожие хеши с учетом порога
        similar_groups = {}
        processed_hashes = set()

        phash_list = list(phash_groups.keys())

        print("\nПоиск визуально похожих изображений...")
        for i, hash1 in enumerate(tqdm(phash_list)):
            if hash1 in processed_hashes:
                continue

            similar = [hash1]
            hash1_obj = imagehash.hex_to_hash(hash1)

            # Сравниваем с остальными хешами
            for hash2 in phash_list[i+1:]:
                if hash2 in processed_hashes:
                    continue

                hash2_obj = imagehash.hex_to_hash(hash2)
                distance = hash1_obj - hash2_obj  # Hamming distance

                if distance <= self.phash_threshold:
                    similar.append(hash2)
                    processed_hashes.add(hash2)

            if len(similar) > 1 or len(phash_groups[hash1]) > 1:
                # Объединяем все изображения из похожих групп
                all_images = []
                for h in similar:
                    all_images.extend(phash_groups[h])

                if len(all_images) > 1:
                    similar_groups[hash1] = all_images
                    processed_hashes.add(hash1)

        return similar_groups

    def analyze_cross_dataset_duplicates(
        self,
        duplicates: Dict[str, List[ImageInfo]]
    ) -> Dict[str, int]:
        """
        Анализирует дубликаты между датасетами.

        Args:
            duplicates: Группы дубликатов

        Returns:
            Статистика дубликатов между датасетами
        """
        cross_stats = defaultdict(int)

        for imgs in duplicates.values():
            datasets = set(img.dataset for img in imgs)
            if len(datasets) > 1:
                # Дубликаты найдены в разных датасетах
                datasets_key = " <-> ".join(sorted(datasets))
                cross_stats[datasets_key] += 1

        return dict(cross_stats)

    def generate_report(self) -> DuplicateReport:
        """
        Генерирует полный отчет о дубликатах.

        Returns:
            Объект DuplicateReport с результатами анализа
        """
        print("\n" + "="*60)
        print("АНАЛИЗ ДУБЛИКАТОВ")
        print("="*60)

        # Точные дубликаты
        exact_dups = self.find_exact_duplicates()
        exact_dup_count = sum(len(imgs) - 1 for imgs in exact_dups.values())

        print(f"\n[OK] Точные дубликаты (SHA-1):")
        print(f"  - Групп дубликатов: {len(exact_dups)}")
        print(f"  - Всего дублирующихся изображений: {exact_dup_count}")

        # Визуально похожие
        perceptual_dups = self.find_perceptual_duplicates()
        perceptual_dup_count = sum(len(imgs) - 1 for imgs in perceptual_dups.values())

        print(f"\n[OK] Визуально похожие (pHash, порог={self.phash_threshold}):")
        print(f"  - Групп похожих изображений: {len(perceptual_dups)}")
        print(f"  - Всего похожих изображений: {perceptual_dup_count}")

        # Межбазовые дубликаты
        cross_exact = self.analyze_cross_dataset_duplicates(exact_dups)
        cross_perceptual = self.analyze_cross_dataset_duplicates(perceptual_dups)

        print(f"\n[OK] Дубликаты между датасетами (точные):")
        for datasets, count in cross_exact.items():
            print(f"  - {datasets}: {count} групп")

        print(f"\n[OK] Дубликаты между датасетами (визуально похожие):")
        for datasets, count in cross_perceptual.items():
            print(f"  - {datasets}: {count} групп")

        # Формируем отчет
        report = DuplicateReport(
            total_images=len(self.images_info),
            exact_duplicates=exact_dup_count,
            perceptual_duplicates=perceptual_dup_count,
            duplicate_groups_exact=[
                [img.path for img in imgs] for imgs in exact_dups.values()
            ],
            duplicate_groups_perceptual=[
                [img.path for img in imgs] for imgs in perceptual_dups.values()
            ],
            cross_dataset_duplicates={
                'exact': cross_exact,
                'perceptual': cross_perceptual
            }
        )

        return report

    def save_detailed_report(self, output_dir: Path):
        """
        Сохраняет подробные отчеты в CSV и JSON.

        Args:
            output_dir: Директория для сохранения отчетов
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Сохраняем информацию о всех изображениях
        df_all = pd.DataFrame([img.to_dict() for img in self.images_info])
        all_images_path = output_dir / "all_images_info.csv"
        df_all.to_csv(all_images_path, index=False, encoding='utf-8-sig')
        print(f"\n[OK] Сохранена информация о всех изображениях: {all_images_path}")

        # 2. Сохраняем точные дубликаты
        exact_dups = self.find_exact_duplicates()
        if exact_dups:
            exact_records = []
            for group_id, (sha1, imgs) in enumerate(exact_dups.items(), 1):
                for img in imgs:
                    exact_records.append({
                        'group_id': group_id,
                        'sha1': sha1,
                        **img.to_dict()
                    })

            df_exact = pd.DataFrame(exact_records)
            exact_path = output_dir / "exact_duplicates.csv"
            df_exact.to_csv(exact_path, index=False, encoding='utf-8-sig')
            print(f"[OK] Сохранены точные дубликаты: {exact_path}")

        # 3. Сохраняем визуально похожие
        perceptual_dups = self.find_perceptual_duplicates()
        if perceptual_dups:
            perceptual_records = []
            for group_id, (phash, imgs) in enumerate(perceptual_dups.items(), 1):
                for img in imgs:
                    perceptual_records.append({
                        'group_id': group_id,
                        'phash': phash,
                        **img.to_dict()
                    })

            df_perceptual = pd.DataFrame(perceptual_records)
            perceptual_path = output_dir / "perceptual_duplicates.csv"
            df_perceptual.to_csv(perceptual_path, index=False, encoding='utf-8-sig')
            print(f"[OK] Сохранены визуально похожие: {perceptual_path}")

        # 4. Генерируем и сохраняем общий отчет
        report = self.generate_report()
        report_path = output_dir / "duplicate_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[OK] Сохранен общий отчет: {report_path}")

        # 5. Создаем текстовый summary
        summary_path = output_dir / "summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write("ОТЧЕТ ОБ АНАЛИЗЕ ДУБЛИКАТОВ\n")
            f.write("="*60 + "\n\n")
            f.write(f"Всего проанализировано изображений: {report.total_images}\n")
            f.write(f"Точных дубликатов (SHA-1): {report.exact_duplicates}\n")
            f.write(f"Визуально похожих (pHash): {report.perceptual_duplicates}\n\n")

            f.write("Дубликаты между датасетами (точные):\n")
            for datasets, count in report.cross_dataset_duplicates.get('exact', {}).items():
                f.write(f"  {datasets}: {count} групп\n")

            f.write("\nДубликаты между датасетами (визуально похожие):\n")
            for datasets, count in report.cross_dataset_duplicates.get('perceptual', {}).items():
                f.write(f"  {datasets}: {count} групп\n")

        print(f"[OK] Сохранен текстовый summary: {summary_path}")
        print(f"\n{'='*60}")
        print("Все отчеты успешно сохранены!")
        print(f"{'='*60}\n")
