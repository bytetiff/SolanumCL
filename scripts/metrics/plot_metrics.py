"""
Полная таблица по всем 10 прогонам + графики метрик.
Сохраняет:
  reports/full_table.csv
  reports/plots/01_accuracy_bars.png
  reports/plots/02_accuracy_boxplots.png
  reports/plots/03_bwt_forgetting.png
  reports/plots/04_heatmap_all_runs.png
  reports/plots/05_per_run_lines.png
"""

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── пути ──────────────────────────────────────────────────────────────────────
RUNS_DIR   = Path('reports/runs')
OUT_DIR    = Path('reports/plots')
TABLE_PATH = Path('reports/full_table.csv')
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── загрузка данных ────────────────────────────────────────────────────────────
records = []
for run_dir in sorted(RUNS_DIR.glob('run_*')):
    p = run_dir / 'metrics.json'
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding='utf-8'))
    row = {'run': d['run_id']}
    for k, v in d.get('accuracy', {}).items():
        row[k] = v * 100
    for k, v in d.get('bwt', {}).items():
        row[f'bwt_{k}'] = v * 100
    for k, v in d.get('forgetting', {}).items():
        row[f'f_{k}'] = v * 100
    records.append(row)

df = pd.DataFrame(records).set_index('run')
print(f"Загружено прогонов: {len(df)}")

# ── красивые имена колонок для таблицы ────────────────────────────────────────
RENAME = {
    'stage1_pv':   'Stage1 → PV',
    'stage2pd_pv': 'Stage2(seq) → PV',
    'stage2pd_pd': 'Stage2(seq) → PD',
    'stage2c_pv':  'Stage2c → PV',
    'stage2c_pd':  'Stage2c → PD',
    'stage3_pv':   'Stage3(seq) → PV',
    'stage3_pd':   'Stage3(seq) → PD',
    'stage3_tv':   'Stage3(seq) → TV',
    'stage3c_pv':  'Stage3c → PV',
    'stage3c_pd':  'Stage3c → PD',
    'stage3c_tv':  'Stage3c → TV',
    'bwt_sequential': 'BWT Sequential',
    'bwt_combined':   'BWT Combined',
    'f_sequential_pv': 'F Sequential PV',
    'f_sequential_pd': 'F Sequential PD',
    'f_sequential_avg':'F Sequential Avg',
    'f_combined_pv':   'F Combined PV',
    'f_combined_pd':   'F Combined PD',
    'f_combined_avg':  'F Combined Avg',
}

# ── сохранить CSV ──────────────────────────────────────────────────────────────
df_pretty = df.rename(columns=RENAME)
# добавить строку mean и std
mean_row = df_pretty.mean().rename('mean')
std_row  = df_pretty.std(ddof=1).rename('std')
df_export = pd.concat([df_pretty, mean_row.to_frame().T, std_row.to_frame().T])
df_export.index.name = 'run'
df_export = df_export.round(5)
df_export.to_csv(TABLE_PATH, encoding='utf-8-sig')
print(f"Таблица сохранена: {TABLE_PATH}")

# ── стиль ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.dpi': 150,
    'font.size': 10,
    'axes.grid': True,
    'grid.alpha': 0.4,
    'axes.spines.top': False,
    'axes.spines.right': False,
})
SEQ_COLOR  = '#E07B54'
COMB_COLOR = '#5B9BD5'
BASE_COLOR = '#7CAE7A'

# ═══════════════════════════════════════════════════════════════════════════════
# ГРАФИК 1 — Grouped bar: accuracy Sequential vs Combined (Stage 3)
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 6))

datasets   = ['PV', 'PD', 'TV']
seq_means  = [df['stage3_pv'].mean(),  df['stage3_pd'].mean(),  df['stage3_tv'].mean()]
seq_stds   = [df['stage3_pv'].std(ddof=1), df['stage3_pd'].std(ddof=1), df['stage3_tv'].std(ddof=1)]
comb_means = [df['stage3c_pv'].mean(), df['stage3c_pd'].mean(), df['stage3c_tv'].mean()]
comb_stds  = [df['stage3c_pv'].std(ddof=1), df['stage3c_pd'].std(ddof=1), df['stage3c_tv'].std(ddof=1)]

x     = np.arange(len(datasets))
width = 0.35

bars1 = ax.bar(x - width/2, seq_means,  width, yerr=seq_stds,  capsize=6,
               color=SEQ_COLOR,  label='Sequential (Naive Fine-tuning)',  alpha=0.9)
bars2 = ax.bar(x + width/2, comb_means, width, yerr=comb_stds, capsize=6,
               color=COMB_COLOR, label='Combined (Joint Training)',       alpha=0.9)

for bar, val in zip(bars1, seq_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=9, color=SEQ_COLOR)
for bar, val in zip(bars2, comb_means):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=9, color=COMB_COLOR)

ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=12)
ax.set_ylabel('Accuracy (%)', fontsize=11)
ax.set_title('Stage 3: Sequential vs Combined — Accuracy по датасетам\n'
             '(mean ± std, n=10, все p < 0.001)', fontsize=12)
ax.set_ylim(0, 115)
ax.legend(fontsize=10)
fig.tight_layout()
fig.savefig(OUT_DIR / '01_accuracy_bars.png')
plt.close(fig)
print("Сохранён: 01_accuracy_bars.png")

# ═══════════════════════════════════════════════════════════════════════════════
# ГРАФИК 2 — Box plots: все метрики accuracy по 10 прогонам
# ═══════════════════════════════════════════════════════════════════════════════
ACC_COLS = [
    ('stage1_pv',   'Stage1\nPV',   BASE_COLOR),
    ('stage2pd_pv', 'Stage2\nPV',   SEQ_COLOR),
    ('stage2pd_pd', 'Stage2\nPD',   SEQ_COLOR),
    ('stage2c_pv',  'Stage2c\nPV',  COMB_COLOR),
    ('stage2c_pd',  'Stage2c\nPD',  COMB_COLOR),
    ('stage3_pv',   'Stage3\nPV',   SEQ_COLOR),
    ('stage3_pd',   'Stage3\nPD',   SEQ_COLOR),
    ('stage3_tv',   'Stage3\nTV',   SEQ_COLOR),
    ('stage3c_pv',  'Stage3c\nPV',  COMB_COLOR),
    ('stage3c_pd',  'Stage3c\nPD',  COMB_COLOR),
    ('stage3c_tv',  'Stage3c\nTV',  COMB_COLOR),
]

fig, ax = plt.subplots(figsize=(14, 6))
data   = [df[col].values for col, _, _ in ACC_COLS]
labels = [lbl for _, lbl, _ in ACC_COLS]
colors = [clr for _, _, clr in ACC_COLS]

bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                medianprops=dict(color='black', linewidth=2),
                whiskerprops=dict(linewidth=1.2),
                capprops=dict(linewidth=1.2))

for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)

ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel('Accuracy (%)', fontsize=11)
ax.set_title('Распределение Accuracy по 10 прогонам (box plot)', fontsize=12)
ax.set_ylim(0, 110)

legend_handles = [
    mpatches.Patch(color=BASE_COLOR,  alpha=0.75, label='Stage 1 (baseline)'),
    mpatches.Patch(color=SEQ_COLOR,   alpha=0.75, label='Sequential'),
    mpatches.Patch(color=COMB_COLOR,  alpha=0.75, label='Combined'),
]
ax.legend(handles=legend_handles, fontsize=9, loc='lower right')
fig.tight_layout()
fig.savefig(OUT_DIR / '02_accuracy_boxplots.png')
plt.close(fig)
print("Сохранён: 02_accuracy_boxplots.png")

# ═══════════════════════════════════════════════════════════════════════════════
# ГРАФИК 3 — BWT и Forgetting Measure (bar + scatter)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# BWT
ax = axes[0]
bwt_seq  = df['bwt_sequential'].values
bwt_comb = df['bwt_combined'].values

positions = [1, 2]
bp1 = ax.boxplot([bwt_seq], positions=[1], patch_artist=True, widths=0.4,
                 medianprops=dict(color='black', linewidth=2))
bp2 = ax.boxplot([bwt_comb], positions=[2], patch_artist=True, widths=0.4,
                 medianprops=dict(color='black', linewidth=2))
bp1['boxes'][0].set_facecolor(SEQ_COLOR);  bp1['boxes'][0].set_alpha(0.75)
bp2['boxes'][0].set_facecolor(COMB_COLOR); bp2['boxes'][0].set_alpha(0.75)

# scatter overlay
np.random.seed(0)
jitter = np.random.uniform(-0.08, 0.08, size=len(bwt_seq))
ax.scatter(1 + jitter, bwt_seq,  color=SEQ_COLOR,  alpha=0.7, s=40, zorder=5)
ax.scatter(2 + jitter, bwt_comb, color=COMB_COLOR, alpha=0.7, s=40, zorder=5)

ax.axhline(0, color='grey', linestyle='--', linewidth=1)
ax.set_xticks([1, 2])
ax.set_xticklabels(['Sequential', 'Combined'], fontsize=11)
ax.set_ylabel('BWT (%)', fontsize=11)
ax.set_title('Backward Transfer (BWT)\n(отрицательный = забывание)', fontsize=11)
ax.annotate(f"mean={bwt_seq.mean():.2f}%",  xy=(1, bwt_seq.mean()),  xytext=(1.15, bwt_seq.mean()-4),  fontsize=9, color=SEQ_COLOR)
ax.annotate(f"mean={bwt_comb.mean():.2f}%", xy=(2, bwt_comb.mean()), xytext=(2.05, bwt_comb.mean()+1), fontsize=9, color=COMB_COLOR)

# Forgetting Measure Avg
ax = axes[1]
f_seq  = df['f_sequential_avg'].values
f_comb = df['f_combined_avg'].values

bp3 = ax.boxplot([f_seq],  positions=[1], patch_artist=True, widths=0.4,
                 medianprops=dict(color='black', linewidth=2))
bp4 = ax.boxplot([f_comb], positions=[2], patch_artist=True, widths=0.4,
                 medianprops=dict(color='black', linewidth=2))
bp3['boxes'][0].set_facecolor(SEQ_COLOR);  bp3['boxes'][0].set_alpha(0.75)
bp4['boxes'][0].set_facecolor(COMB_COLOR); bp4['boxes'][0].set_alpha(0.75)

ax.scatter(1 + jitter, f_seq,  color=SEQ_COLOR,  alpha=0.7, s=40, zorder=5)
ax.scatter(2 + jitter, f_comb, color=COMB_COLOR, alpha=0.7, s=40, zorder=5)

ax.axhline(0, color='grey', linestyle='--', linewidth=1)
ax.set_xticks([1, 2])
ax.set_xticklabels(['Sequential', 'Combined'], fontsize=11)
ax.set_ylabel('Forgetting Measure Avg (%)', fontsize=11)
ax.set_title('Avg Forgetting Measure\n(положительный = забывание)', fontsize=11)
ax.annotate(f"mean={f_seq.mean():.2f}%",  xy=(1, f_seq.mean()),  xytext=(1.1, f_seq.mean()+0.5), fontsize=9, color=SEQ_COLOR)
ax.annotate(f"mean={f_comb.mean():.2f}%", xy=(2, f_comb.mean()), xytext=(2.05, f_comb.mean()-3), fontsize=9, color=COMB_COLOR)

fig.suptitle('Метрики катастрофического забывания по 10 прогонам', fontsize=13)
fig.tight_layout()
fig.savefig(OUT_DIR / '03_bwt_forgetting.png')
plt.close(fig)
print("Сохранён: 03_bwt_forgetting.png")

# ═══════════════════════════════════════════════════════════════════════════════
# ГРАФИК 4 — Heatmap: все 10 прогонов × все метрики accuracy
# ═══════════════════════════════════════════════════════════════════════════════
import matplotlib.cm as cm

ACC_ORDER = ['stage1_pv',
             'stage2pd_pv','stage2pd_pd',
             'stage2c_pv','stage2c_pd',
             'stage3_pv','stage3_pd','stage3_tv',
             'stage3c_pv','stage3c_pd','stage3c_tv']

YLABELS = [
    'Stage1 → PV',
    'Stage2(seq) → PV','Stage2(seq) → PD',
    'Stage2c → PV','Stage2c → PD',
    'Stage3(seq) → PV','Stage3(seq) → PD','Stage3(seq) → TV',
    'Stage3c → PV','Stage3c → PD','Stage3c → TV',
]

heat_data = df[ACC_ORDER].values  # shape: (10, 11)

fig, ax = plt.subplots(figsize=(12, 7))
im = ax.imshow(heat_data.T, aspect='auto', cmap='RdYlGn', vmin=20, vmax=100)

ax.set_xticks(range(len(df)))
ax.set_xticklabels([f'Run {r}' for r in df.index], fontsize=9)
ax.set_yticks(range(len(ACC_ORDER)))
ax.set_yticklabels(YLABELS, fontsize=9)

# числа в ячейках
for i in range(len(df)):
    for j in range(len(ACC_ORDER)):
        val = heat_data[i, j]
        color = 'white' if val < 50 else 'black'
        ax.text(i, j, f'{val:.1f}', ha='center', va='center',
                fontsize=8, color=color)

# разделители этапов
ax.axhline(0.5,  color='white', linewidth=2)
ax.axhline(2.5,  color='white', linewidth=2)
ax.axhline(4.5,  color='white', linewidth=2)
ax.axhline(7.5,  color='white', linewidth=2)

cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label('Accuracy (%)', fontsize=10)

ax.set_title('Heatmap: Accuracy (%) по всем прогонам и метрикам', fontsize=12)
fig.tight_layout()
fig.savefig(OUT_DIR / '04_heatmap_all_runs.png')
plt.close(fig)
print("Сохранён: 04_heatmap_all_runs.png")

# ═══════════════════════════════════════════════════════════════════════════════
# ГРАФИК 5 — Per-run линейный: ключевые метрики по прогонам
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
run_ids = list(df.index)
x = np.arange(len(run_ids))

def plot_metric(ax, col_seq, col_comb, title, ylabel):
    ax.plot(x, df[col_seq].values,  'o-', color=SEQ_COLOR,  label='Sequential', linewidth=1.5, markersize=6)
    ax.plot(x, df[col_comb].values, 's-', color=COMB_COLOR, label='Combined',   linewidth=1.5, markersize=6)
    ax.axhline(df[col_seq].mean(),  color=SEQ_COLOR,  linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(df[col_comb].mean(), color=COMB_COLOR, linestyle='--', alpha=0.5, linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f'R{r}' for r in run_ids], fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.legend(fontsize=8)

plot_metric(axes[0,0], 'stage3_pv',  'stage3c_pv',  'PV: Stage3 seq vs Stage3c', 'Accuracy (%)')
plot_metric(axes[0,1], 'stage3_pd',  'stage3c_pd',  'PD: Stage3 seq vs Stage3c', 'Accuracy (%)')
plot_metric(axes[1,0], 'stage3_tv',  'stage3c_tv',  'TV: Stage3 seq vs Stage3c', 'Accuracy (%)')

# BWT
ax = axes[1,1]
ax.plot(x, df['bwt_sequential'].values, 'o-', color=SEQ_COLOR,  label='BWT Sequential', linewidth=1.5, markersize=6)
ax.plot(x, df['bwt_combined'].values,   's-', color=COMB_COLOR, label='BWT Combined',   linewidth=1.5, markersize=6)
ax.axhline(0, color='grey', linestyle='--', linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels([f'R{r}' for r in run_ids], fontsize=8)
ax.set_title('BWT по прогонам', fontsize=10)
ax.set_ylabel('BWT (%)', fontsize=9)
ax.legend(fontsize=8)

fig.suptitle('Метрики по каждому из 10 прогонов (пунктир = mean)', fontsize=12)
fig.tight_layout()
fig.savefig(OUT_DIR / '05_per_run_lines.png')
plt.close(fig)
print("Сохранён: 05_per_run_lines.png")

# ── итог ──────────────────────────────────────────────────────────────────────
print(f"\nВсе файлы сохранены в: {OUT_DIR}/")
print(f"Таблица: {TABLE_PATH}")

# ── вывод полной таблицы в консоль ────────────────────────────────────────────
print("\n" + "="*80)
print("ПОЛНАЯ ТАБЛИЦА (accuracy, %)")
print("="*80)
display_cols = [c for c in df.columns if not c.startswith('f_') and not c.startswith('bwt_')]
print(df[display_cols].rename(columns=RENAME).round(3).to_string())
print("\nBWT и Forgetting:")
bwt_f_cols = [c for c in df.columns if c.startswith('bwt_') or c.startswith('f_')]
print(df[bwt_f_cols].rename(columns=RENAME).round(3).to_string())
