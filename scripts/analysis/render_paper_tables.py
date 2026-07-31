import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent.parent / 'reports' / 'plots'
OUT.mkdir(parents=True, exist_ok=True)

FONT = 'Times New Roman'

ROW_COLORS = ['#f5f5f5', 'white', '#f5f5f5', 'white']


def _header_style(tbl, n_cols: int) -> None:
    for j in range(n_cols):
        cell = tbl[0, j]
        cell.set_facecolor('#2c3e50')
        cell.set_text_props(color='white', fontfamily=FONT, fontweight='bold')
        cell.set_edgecolor('white')


def _parse_mean(cell_str: str) -> float:
    return float(cell_str.replace('−', '-').split('±')[0])


rows1 = [
    ['Naive FT', '98.18±0.40', '28.48±7.03', '22.33±4.23', '49.66±2.52', '−7.03±3.30'],
    ['EWC',      '50.96±8.30', '46.52±5.30', '88.39±1.34', '61.95±3.49', '−32.15±5.47'],
    ['EASE',     '99.17±0.10', '63.33±2.12', '62.61±0.95', '75.04±0.68', '−0.98±0.74'],
    ['InfLoRA',  '99.78±0.02', '53.64±1.06', '55.74±1.02', '69.72±0.42', '−0.04±0.00'],
]
cols1 = ['Метод', 'PV, %', 'PD, %', 'TV, %', 'Avg, %', 'BWT, %']

best_avg_row = max(range(len(rows1)), key=lambda i: _parse_mean(rows1[i][4]))
best_bwt_row = max(range(len(rows1)), key=lambda i: _parse_mean(rows1[i][5]))

fig1, ax1 = plt.subplots(figsize=(7.2, 1.6))
ax1.axis('off')

tbl1 = ax1.table(
    cellText=rows1,
    colLabels=cols1,
    loc='center',
    cellLoc='center',
)
tbl1.auto_set_font_size(False)
tbl1.set_fontsize(9)
tbl1.scale(1, 1.55)

_header_style(tbl1, len(cols1))

for i, row in enumerate(rows1):
    for j in range(len(cols1)):
        cell = tbl1[i + 1, j]
        cell.set_facecolor(ROW_COLORS[i % len(ROW_COLORS)])
        cell.set_text_props(fontfamily=FONT)
        cell.set_edgecolor('#cccccc')
        if j == 4 and i == best_avg_row:
            cell.set_text_props(fontfamily=FONT, fontweight='bold', color='#1a6b1a')
        if j == 5 and i == best_bwt_row:
            cell.set_text_props(fontfamily=FONT, fontweight='bold', color='#1a6b1a')

ax1.set_title(
    'Таблица 1 — Точность классификации (Class-IL, mean ± std, 10 запусков)',
    fontfamily=FONT, fontsize=9, pad=6, loc='left'
)

fig1.tight_layout()
p1 = OUT / 'paper_table1_accuracy.png'
fig1.savefig(p1, dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig1)
print(f'[OK] {p1}')


rows2 = [
    ['Naive FT',  '7.13',  '18.73', '27 831 663', '0',    '0'],
    ['EWC',       '7.18',  '18.69', '27 831 663', '0',    '0'],
    ['EASE',      '40.43', '67.23', '2 265 984',  '8.64', '0.10'],
    ['InfLoRA',   '39.26', '69.59', '1 382 400',  '5.27', '0.10'],
]
cols2 = ['Метод', 'ms/b1', 'ms/b32', 'CIL-параметры', 'Адаптеры, МБ', 'Буфер, МБ']

fig2, ax2 = plt.subplots(figsize=(7.2, 1.6))
ax2.axis('off')

tbl2 = ax2.table(
    cellText=rows2,
    colLabels=cols2,
    loc='center',
    cellLoc='center',
)
tbl2.auto_set_font_size(False)
tbl2.set_fontsize(9)
tbl2.scale(1, 1.55)

_header_style(tbl2, len(cols2))

best_ms_row = min(range(len(rows2)), key=lambda i: float(rows2[i][1]))

for i, row in enumerate(rows2):
    for j in range(len(cols2)):
        cell = tbl2[i + 1, j]
        cell.set_facecolor(ROW_COLORS[i % len(ROW_COLORS)])
        cell.set_text_props(fontfamily=FONT)
        cell.set_edgecolor('#cccccc')
        if j in (1, 2) and i == best_ms_row:
            cell.set_text_props(fontfamily=FONT, fontweight='bold', color='#1a6b1a')

ax2.set_title(
    'Таблица 2 — Характеристики инференса (синтетический батч, XPU BF16)',
    fontfamily=FONT, fontsize=9, pad=6, loc='left'
)

fig2.tight_layout()
p2 = OUT / 'paper_table2_inference.png'
fig2.savefig(p2, dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig2)
print(f'[OK] {p2}')
