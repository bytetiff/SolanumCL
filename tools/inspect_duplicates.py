"""
Визуальная инспекция групп perceptual-дубликатов.

Сохраняет коллажи групп для ручной проверки:
  reports/duplicates/collages_tv/      — группы TomatoVillage
  reports/duplicates/collages_cross/   — межбазовые группы

Запуск:
    python inspect_duplicates.py
    python inspect_duplicates.py --max-groups 50 --thumb-size 200
"""

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def make_collage(image_paths: list[str], labels: list[str],
                 thumb_size: int = 224, padding: int = 8,
                 header: str = "") -> Image.Image:
    """
    Создаёт горизонтальный коллаж из изображений с подписями.
    При большом количестве изображений укладывает в сетку (max 4 в ряд).
    """
    n = len(image_paths)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols

    cell_w = thumb_size
    cell_h = thumb_size + 28  # место под подпись

    header_h = 24 if header else 0
    canvas_w = cols * cell_w + (cols + 1) * padding
    canvas_h = rows * cell_h + (rows + 1) * padding + header_h

    canvas = Image.new('RGB', (canvas_w, canvas_h), color=(240, 240, 240))
    draw = ImageDraw.Draw(canvas)

    # Заголовок группы
    if header:
        draw.text((padding, 4), header, fill=(60, 60, 60))

    for idx, (path, label) in enumerate(zip(image_paths, labels)):
        row = idx // cols
        col = idx % cols
        x = padding + col * (cell_w + padding)
        y = header_h + padding + row * (cell_h + padding)

        try:
            img = Image.open(path).convert('RGB')
            img.thumbnail((thumb_size, thumb_size), Image.LANCZOS)
            # Центрируем в ячейке
            offset_x = (thumb_size - img.width) // 2
            offset_y = (thumb_size - img.height) // 2
            canvas.paste(img, (x + offset_x, y + offset_y))
        except Exception as e:
            draw.rectangle([x, y, x + thumb_size, y + thumb_size],
                           outline=(200, 0, 0), width=2)
            draw.text((x + 4, y + 4), f"ERR\n{e}", fill=(200, 0, 0))

        # Подпись: class_name (укороченная) + имя файла
        short_label = label[:30] + '…' if len(label) > 30 else label
        draw.text((x, y + thumb_size + 4), short_label,
                  fill=(40, 40, 40))

    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='reports/duplicates/perceptual_duplicates.csv')
    parser.add_argument('--max-groups', type=int, default=40,
                        help='Максимум групп для сохранения (default: 40)')
    parser.add_argument('--thumb-size', type=int, default=200,
                        help='Размер миниатюры px (default: 200)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    print(f"Загружено записей: {len(df)}")
    print(f"Групп всего: {df['group_id'].nunique()}")

    # ── Межбазовые группы ────────────────────────────────────────────────────
    cross_dir = Path('reports/duplicates/collages_cross')
    cross_dir.mkdir(parents=True, exist_ok=True)

    cross_group_ids = (
        df.groupby('group_id')['dataset']
        .nunique()
        .pipe(lambda s: s[s > 1].index)
        .tolist()
    )
    print(f"\nМежбазовых групп: {len(cross_group_ids)}")

    for gid in cross_group_ids:
        grp = df[df['group_id'] == gid]
        paths = grp['path'].tolist()
        labels = [
            f"{row['dataset'][:2]}:{row['class_name']}\n{Path(row['path']).name}"
            for _, row in grp.iterrows()
        ]
        header = (f"Group {gid} | "
                  + " + ".join(sorted(grp['dataset'].unique())))
        collage = make_collage(paths, labels,
                               thumb_size=args.thumb_size, header=header)
        collage.save(cross_dir / f"group_{gid:04d}.jpg", quality=90)

    print(f"[OK] Межбазовые коллажи: {cross_dir}")

    # ── TomatoVillage-внутренние группы ──────────────────────────────────────
    tv_dir = Path('reports/duplicates/collages_tv')
    tv_dir.mkdir(parents=True, exist_ok=True)

    tv_groups = (
        df.groupby('group_id')['dataset']
        .apply(lambda x: set(x) == {'TomatoVillage'})
        .pipe(lambda s: s[s].index)
        .tolist()
    )
    print(f"TomatoVillage-внутренних групп: {len(tv_groups)}")

    random.seed(args.seed)
    sample = random.sample(tv_groups, min(args.max_groups, len(tv_groups)))
    print(f"Сохраняем {len(sample)} случайных групп...")

    for gid in sorted(sample):
        grp = df[df['group_id'] == gid]
        paths = grp['path'].tolist()
        labels = [
            f"{row['class_name']}\n{Path(row['path']).name}"
            for _, row in grp.iterrows()
        ]
        n = len(paths)
        header = f"Group {gid} | {n} изображений | {grp['class_name'].iloc[0]}"
        collage = make_collage(paths, labels,
                               thumb_size=args.thumb_size, header=header)
        collage.save(tv_dir / f"group_{gid:04d}.jpg", quality=90)

    print(f"[OK] TomatoVillage коллажи: {tv_dir}")

    # ── Сводка по размерам групп ──────────────────────────────────────────────
    group_sizes = df.groupby('group_id').size()
    print(f"\nРаспределение размеров групп:")
    print(group_sizes.value_counts().sort_index().to_string())


if __name__ == '__main__':
    main()
