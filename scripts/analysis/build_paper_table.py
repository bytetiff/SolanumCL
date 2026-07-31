
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT  = ROOT / 'reports' / 'paper_table.txt'


ACC_SOURCES = {
    'Naive FT': ROOT / 'reports' / 'mammoth' / 'cil_naive_ft_results.json',
    'EWC':      ROOT / 'reports' / 'mammoth' / 'ewc_results.json',
    'EASE':     ROOT / 'reports' / 'mammoth' / 'ease_results.json',
    'InfLoRA':  ROOT / 'reports' / 'mammoth' / 'inflora_results.json',
    'SGFR v2':  ROOT / 'reports' / 'runs'    / 'sgfr' / 'sgfr_sgfr_b50_results.json',
}

TASK_NAMES = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
TASK_SHORT = ['PV',          'PD',       'TV']

# Stage-1 PV test accuracy (measured on checkpoints/stage1/stage1_plantvillage_best.pth)
# Used to correct Naive FT BWT: R[0][0] was ~12.7% (random head, 0 epochs on Task 0)
# True R[0][0] = Stage-1 PV test accuracy
STAGE1_PV_ACC = 99.95840


def load_acc(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f'Не найден файл: {path}')
    with open(path, encoding='utf-8') as f:
        runs = json.load(f)
    if not isinstance(runs, list):
        runs = [runs]

    result = {'n': len(runs)}
    for tn, ts in zip(TASK_NAMES, TASK_SHORT):
        vals = [r['accuracy'][tn] for r in runs if tn in r.get('accuracy', {})]
        result[ts] = (float(np.mean(vals)),
                      float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0))

    method_name = runs[0].get('method', '')
    if ('Naive' in method_name or 'naive' in method_name) and all('R_matrix' in r for r in runs):
        bwts = []
        for r in runs:
            mat = r['R_matrix']
            r02 = mat[0][2]
            r11 = mat[1][1]
            r12 = mat[1][2]
            bwt_c = float(np.mean([r02 - STAGE1_PV_ACC, r12 - r11]))
            bwts.append(bwt_c)
    else:
        bwts = [r['bwt'] for r in runs if 'bwt' in r]
    result['BWT'] = (float(np.mean(bwts)),
                     float(np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0))

    avgs = [r.get('avg_acc', np.mean([r['accuracy'][tn] for tn in TASK_NAMES]))
            for r in runs]
    result['Avg'] = (float(np.mean(avgs)),
                     float(np.std(avgs, ddof=1) if len(avgs) > 1 else 0.0))

    return result


def load_inf(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f'Не найден файл: {path}')
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    out = {}
    for r in data['results']:
        name = r['method'].replace(' (Class-IL)', '')
        out[name] = r
    return out


def fmt_acc(mean: float, std: float) -> str:
    return f'{mean:.5f} ± {std:.5f}'


def fmt_ms(val: float) -> str:
    return f'{val:.2f}'


def fmt_int(val: int) -> str:
    return f'{val:,}'


# Main

def main():
    acc = {}
    for method, path in ACC_SOURCES.items():
        try:
            acc[method] = load_acc(path)
            n = acc[method]['n']
            print(f'[OK] {method}: {n} run(s)')
        except FileNotFoundError as e:
            print(f'[WARN] {e}')
            acc[method] = None

    inf_path = ROOT / 'reports' / 'inference_profiling.json'
    try:
        inf = load_inf(inf_path)
        print(f'[OK] inference_profiling.json: {len(inf)} метода')
    except FileNotFoundError as e:
        print(f'[WARN] {e}')
        inf = {}

    W1 = 120
    lines = []
    lines.append('=' * W1)
    lines.append('  PAPER TABLE — Accuracy (Class-IL, mean ± std, 5 decimal places)')
    lines.append('=' * W1)

    hdr = (f"  {'Method':<14} {'PV':^24} {'PD':^24} {'TV':^24} "
           f"{'Avg':^24} {'BWT':^24} {'n':>3}")
    lines.append(hdr)
    lines.append('  ' + '-' * (W1 - 2))

    for method in ['Naive FT', 'EWC', 'EASE', 'InfLoRA', 'SGFR v2']:
        d = acc.get(method)
        if d is None:
            lines.append(f"  {method:<14} {'N/A':^24} {'N/A':^24} {'N/A':^24} "
                         f"{'N/A':^24} {'N/A':^24} {'?':>3}")
            continue
        pv  = fmt_acc(*d['PV'])
        pd  = fmt_acc(*d['PD'])
        tv  = fmt_acc(*d['TV'])
        avg = fmt_acc(*d['Avg'])
        bwt = fmt_acc(*d['BWT'])
        n   = d['n']
        lines.append(f"  {method:<14} {pv:^24} {pd:^24} {tv:^24} "
                     f"{avg:^24} {bwt:^24} {n:>3}")

    lines.append('  ' + '-' * (W1 - 2))
    lines.append('  BWT < 0 = forgetting (negative = loss of previous tasks)')
    lines.append('  * Naive FT BWT corrected: R[0][0] = Stage-1 PV test acc (99.96%) instead of random head (~12.7%)')
    lines.append('')

    W2 = 110
    lines.append('=' * W2)
    lines.append('  PAPER TABLE — Inference (synthetic, XPU BF16)')
    lines.append('=' * W2)
    lines.append(f"  {'Method':<14} {'ms/b1':>8} {'ms/b32':>9} "
                 f"{'CIL params':>14} {'Adapter MB':>11} {'Buffer MB':>10}")
    lines.append('  ' + '-' * (W2 - 2))

    for method in ['Naive FT', 'EWC', 'EASE', 'InfLoRA', 'SGFR v2']:
        r = inf.get(method)
        if r is None:
            lines.append(f"  {method:<14} {'N/A':>8} {'N/A':>9} "
                         f"{'N/A':>14} {'N/A':>11} {'N/A':>10}")
            continue
        ms_b1  = fmt_ms(r.get('ms_b1',  r.get('ms_img',  float('nan'))))
        ms_b32 = fmt_ms(r['ms_b32'])
        n_cil  = fmt_int(r['n_cil'])
        adapt  = f"{r['adapter_mb']:.3f}"
        buf    = f"{r['buffer_mb']:.3f}"
        lines.append(f"  {method:<14} {ms_b1:>8} {ms_b32:>9} "
                     f"{n_cil:>14} {adapt:>11} {buf:>10}")

    lines.append('  ' + '-' * (W2 - 2))
    lines.append('  ms/b1  = batch=1 (single image, online inference)')
    lines.append('  ms/b32 = batch=32 (server inference)')
    lines.append('  Adapter MB = доп. веса в модели (EASE: 3 адаптера)')
    lines.append('  Buffer MB  = внешнее хранилище (SGFR: feature buffer; EASE: прототипы)')
    lines.append('')

    lines.append('=' * W2)
    lines.append('  PAPER TABLE — Combined (accuracy + inference)')
    lines.append('=' * W2)
    lines.append(f"  {'Method':<14} {'PV':^18} {'PD':^18} {'TV':^18} "
                 f"{'BWT':^14} {'ms/b1':>7} {'ms/b32':>8} {'CIL params':>14}")
    lines.append('  ' + '-' * (W2 - 2))

    for method in ['Naive FT', 'EWC', 'EASE', 'InfLoRA', 'SGFR v2']:
        d = acc.get(method)
        r = inf.get(method)

        pv  = f"{d['PV'][0]:.5f}±{d['PV'][1]:.5f}"  if d else 'N/A'
        pd  = f"{d['PD'][0]:.5f}±{d['PD'][1]:.5f}"  if d else 'N/A'
        tv  = f"{d['TV'][0]:.5f}±{d['TV'][1]:.5f}"  if d else 'N/A'
        bwt = f"{d['BWT'][0]:+.5f}±{d['BWT'][1]:.5f}" if d else 'N/A'

        ms_b1  = fmt_ms(r.get('ms_b1', r.get('ms_img', float('nan')))) if r else 'N/A'
        ms_b32 = fmt_ms(r['ms_b32']) if r else 'N/A'
        n_cil  = fmt_int(r['n_cil']) if r else 'N/A'

        lines.append(f"  {method:<14} {pv:^18} {pd:^18} {tv:^18} "
                     f"{bwt:^14} {ms_b1:>7} {ms_b32:>8} {n_cil:>14}")

    lines.append('  ' + '-' * (W2 - 2))
    lines.append('=' * W2)

    table = '\n'.join(lines)
    print('\n' + table)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write(table + '\n')
    print(f'\n[OK] Saved: {OUT}')


if __name__ == '__main__':
    main()
