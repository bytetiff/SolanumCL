import pandas as pd
from pathlib import Path
from collections import defaultdict

df = pd.read_csv('reports/duplicates/perceptual_duplicates.csv')

# Для каждой группы — оставить 1, удалить остальные
# Приоритет сохранения: train > val > test > (no split)
SPLIT_PRIORITY = {'train': 0, 'val': 1, 'test': 2, 'unknown': 3}

def get_split(p):
    for part in Path(p).parts:
        if part in SPLIT_PRIORITY:
            return part
    return 'unknown'

df['split'] = df['path'].apply(get_split)

deleted, kept = 0, 0
for gid, grp in df.groupby('group_id'):
    grp_sorted = grp.sort_values('split', key=lambda s: s.map(SPLIT_PRIORITY))
    keep_path = grp_sorted.iloc[0]['path']
    for _, row in grp_sorted.iterrows():
        p = Path(row['path'])
        if row['path'] == keep_path or not p.exists():
            kept += 1
            continue
        p.unlink()
        deleted += 1

print(f'Удалено: {deleted}, оставлено: {kept}')
