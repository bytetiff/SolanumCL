
import json
import sys
from pathlib import Path

import numpy as np

ROOT    = Path(__file__).resolve().parent.parent.parent
RUNS    = ROOT / 'reports' / 'runs'
OUT_DIR = ROOT / 'reports' / 'icdm-2026'
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Helpers

def load_runs(run_dir: Path):
    paths = sorted(run_dir.glob('run_*_result.json'))
    if not paths:
        return []
    return [json.load(open(p)) for p in paths]


def agg(runs, key):
    vals = [r[key] for r in runs if key in r]
    if not vals:
        return None, None
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    return m, s


def fmt(mean, std, sign=False, bold=False, n=None):
    if mean is None:
        return r'\text{--}'
    prefix = '+' if sign and mean > 0 else ''
    note   = r'$^\dagger$' if (n is not None and n == 1) else ''
    val    = f'{prefix}{mean:.2f}\\pm{std:.2f}'
    if bold:
        return f'$\\mathbf{{{val}}}${note}'
    return f'${val}${note}'


def best_indices(rows, col_idx, higher_is_better=True):
    """Return indices of best and second-best in column."""
    vals = [(i, rows[i][col_idx]) for i in range(len(rows))
            if rows[i][col_idx] is not None]
    if not vals:
        return set(), set()
    vals.sort(key=lambda x: x[1], reverse=higher_is_better)
    best   = {vals[0][0]}
    second = {vals[1][0]} if len(vals) > 1 else set()
    return best, second


# LeafNet-CIL table

LEAFNET_METHODS = [
    ('Finetuning', 'naiveft_leafnet_e10_imgnet',       '0',      '67,672'),
    ('GACL',       'gacl_leafnet_r1.0_imgnet',         '5.3',    '657,408'),
    ('EASE',       'ease_leafnet_b64_imgnet',           '21.2',   '10.6M'),
    ('DER++',      'derpp_leafnet_imgnet',              '17.1',   '67,672'),
    ('SGFR',       'sgfr_leafnet_psize_imgnet_ae5000',  '13.5',   '67,672'),
    ('FeCAM',      'fecam_leafnet_imgnet',              '207.9',  '0'),
]


def build_leafnet():
    rows = []
    for label, dirname, mem_mb, params in LEAFNET_METHODS:
        runs = load_runs(RUNS / dirname)
        if not runs:
            print(f'  [WARN] No runs found: {dirname}')
            continue
        faa_m, faa_s = agg(runs, 'avg_acc')
        bwt_m, bwt_s = agg(runs, 'bwt')
        fm_m,  fm_s  = agg(runs, 'avg_forgetting')
        rows.append({
            'label':  label,
            'n':      len(runs),
            'faa':    (faa_m, faa_s),
            'bwt':    (bwt_m, bwt_s),
            'fm':     (fm_m,  fm_s),
            'mem':    mem_mb,
            'params': params,
        })
        print(f'  {label:12s}  n={len(runs):2d}  '
              f'FAA={faa_m:.2f}±{faa_s:.2f}  '
              f'BWT={bwt_m:+.2f}±{bwt_s:.2f}  '
              f'FM={fm_m:.2f}±{fm_s:.2f}')
    return rows


def latex_leafnet(rows):
    lines = []
    lines += [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{LeafNet-CIL results (14 tasks, 88 classes, $n=10$ seeds). '
        r'Memory: replay buffer or classifier storage. '
        r'Best FAA/BWT/FM in each column underlined.}',
        r'\label{tab:main}',
        r'\setlength{\tabcolsep}{4pt}',
        r'\small',
        r'\begin{tabular}{lcccccc}',
        r'\toprule',
        r'Method & FAA (\%) & BWT (\%) & FM (\%) & Memory & Params \\',
        r'\midrule',
    ]

    faa_vals = [r['faa'][0] for r in rows]
    bwt_vals = [r['bwt'][0] for r in rows]
    fm_vals  = [r['fm'][0]  for r in rows]

    best_faa = max(faa_vals)
    best_bwt = max(bwt_vals)
    best_fm  = min(fm_vals)

    for r in rows:
        faa_m, faa_s = r['faa']
        bwt_m, bwt_s = r['bwt']
        fm_m,  fm_s  = r['fm']
        mem   = r['mem']    or r'\text{--}'
        prm   = r['params'] or r'\text{--}'
        n_note = r'$^\dagger$' if r['n'] == 1 else ''

        def cell(m, s, best_val, sign=False):
            val = f'{("+" if sign and m > 0 else "")}{m:.2f}\\!\\pm\\!{s:.2f}'
            if abs(m - best_val) < 1e-4:
                return f'$\\underline{{{val}}}${n_note}'
            return f'${val}${n_note}'

        row = (
            f'{r["label"]} & '
            f'{cell(faa_m, faa_s, best_faa)} & '
            f'{cell(bwt_m, bwt_s, best_bwt, sign=True)} & '
            f'{cell(fm_m,  fm_s,  best_fm)} & '
            f'{mem}\\,MB & '
            f'{prm} \\\\'
        )
        lines.append(row)
        if r['label'] == 'EASE':
            lines.append(r'\midrule')

    lines += [
        r'\bottomrule',
        r'\multicolumn{6}{l}{$^\dagger$ Single seed.}',
        r'\end{tabular}',
        r'\end{table}',
    ]
    return '\n'.join(lines)


# CIFAR-100 table

CIFAR_METHODS = [
    # (label, dirname, mem_mb)
    ('Finetuning', 'naiveft_cifar100', '0'),
    ('GACL',  'gacl_cifar100',  '5.3'),
    ('EASE',  'ease_cifar100',  '15.1'),
    ('DER++', 'derpp_cifar100', '15.4'),
    ('SGFR',  'sgfr_cifar100',  '15.4'),
    ('FeCAM', 'fecam_cifar100', '235.9'),
]


def build_cifar():
    rows = []
    for label, dirname, mem_mb in CIFAR_METHODS:
        runs = load_runs(RUNS / dirname)
        if not runs:
            print(f'  [WARN] No runs found: {dirname}')
            continue
        faa_m, faa_s = agg(runs, 'avg_acc')
        bwt_m, bwt_s = agg(runs, 'bwt')
        fm_m,  fm_s  = agg(runs, 'avg_forgetting')
        rows.append({
            'label': label,
            'n':     len(runs),
            'faa':   (faa_m, faa_s),
            'bwt':   (bwt_m, bwt_s),
            'fm':    (fm_m,  fm_s),
            'mem':   mem_mb,
        })
        print(f'  {label:8s}  n={len(runs):2d}  '
              f'FAA={faa_m:.2f}±{faa_s:.2f}  '
              f'BWT={bwt_m:+.2f}±{bwt_s:.2f}  '
              f'FM={fm_m:.2f}±{fm_s:.2f}')
    return rows


def latex_cifar(rows):
    lines = []
    lines += [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Seq-CIFAR-100 results (10 tasks, 100 classes, $n=5$ seeds). '
        r'Same frozen ConvNeXt-Tiny backbone as LeafNet-CIL. '
        r'Best value in each column underlined.}',
        r'\label{tab:cifar100}',
        r'\setlength{\tabcolsep}{5pt}',
        r'\small',
        r'\begin{tabular}{lcccc}',
        r'\toprule',
        r'Method & FAA (\%) & BWT (\%) & FM (\%) & Memory \\',
        r'\midrule',
    ]

    best_faa = max(r['faa'][0] for r in rows)
    best_bwt = max(r['bwt'][0] for r in rows)
    best_fm  = min(r['fm'][0]  for r in rows)

    for r in rows:
        faa_m, faa_s = r['faa']
        bwt_m, bwt_s = r['bwt']
        fm_m,  fm_s  = r['fm']

        def cell(m, s, best_val, sign=False):
            val = f'{("+" if sign and m > 0 else "")}{m:.2f}\\!\\pm\\!{s:.2f}'
            if abs(m - best_val) < 1e-4:
                return f'$\\underline{{{val}}}$'
            return f'${val}$'

        lines.append(
            f'{r["label"]} & '
            f'{cell(faa_m, faa_s, best_faa)} & '
            f'{cell(bwt_m, bwt_s, best_bwt, sign=True)} & '
            f'{cell(fm_m,  fm_s,  best_fm)} & '
            f'{r["mem"]}\\,MB \\\\'
        )

    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(lines)


# Plain text summary

def txt_summary(leafnet_rows, cifar_rows):
    w = 76
    lines = ['=' * w, 'LeafNet-CIL  (14 tasks, 88 classes)', '=' * w]
    lines.append(f'{"Method":<12} {"n":>3}  {"FAA":>14}  {"BWT":>14}  {"FM":>12}  {"Mem":>8}')
    lines.append('-' * w)
    for r in leafnet_rows:
        faa = f'{r["faa"][0]:.2f}±{r["faa"][1]:.2f}%'
        bwt = f'{r["bwt"][0]:+.2f}±{r["bwt"][1]:.2f}%'
        fm  = f'{r["fm"][0]:.2f}±{r["fm"][1]:.2f}%'
        mem = f'{r["mem"]} MB' if r["mem"] else 'none'
        lines.append(f'{r["label"]:<12} {r["n"]:>3}  {faa:>14}  {bwt:>14}  {fm:>12}  {mem:>8}')

    lines += ['', '=' * w, 'Seq-CIFAR-100  (10 tasks, 100 classes)', '=' * w]
    lines.append(f'{"Method":<8} {"n":>3}  {"FAA":>14}  {"BWT":>14}  {"FM":>12}  {"Mem":>8}')
    lines.append('-' * w)
    for r in cifar_rows:
        faa = f'{r["faa"][0]:.2f}±{r["faa"][1]:.2f}%'
        bwt = f'{r["bwt"][0]:+.2f}±{r["bwt"][1]:.2f}%'
        fm  = f'{r["fm"][0]:.2f}±{r["fm"][1]:.2f}%'
        mem = f'{r["mem"]} MB'
        lines.append(f'{r["label"]:<8} {r["n"]:>3}  {faa:>14}  {bwt:>14}  {fm:>12}  {mem:>8}')

    return '\n'.join(lines)


# Main

def main():
    print('\nLeafNet-CIL:')
    leafnet_rows = build_leafnet()

    print('\nSec-CIFAR-100:')
    cifar_rows = build_cifar()

    tex_ln = latex_leafnet(leafnet_rows)
    tex_c  = latex_cifar(cifar_rows)
    txt    = txt_summary(leafnet_rows, cifar_rows)

    (OUT_DIR / 'table_leafnet.tex').write_text(tex_ln, encoding='utf-8')
    (OUT_DIR / 'table_cifar100.tex').write_text(tex_c,  encoding='utf-8')
    (OUT_DIR / 'paper_table.txt').write_text(txt,   encoding='utf-8')

    print(f'\n{txt}')
    print(f'\nSaved:')
    print(f'  {OUT_DIR}/table_leafnet.tex')
    print(f'  {OUT_DIR}/table_cifar100.tex')
    print(f'  {OUT_DIR}/paper_table.txt')


if __name__ == '__main__':
    main()
