
import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}


def _compute_hashes(path_str: str):
    try:
        from PIL import Image
        import struct

        path = Path(path_str)

        # SHA-1
        sha1 = hashlib.sha1()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                sha1.update(chunk)
        sha1_hex = sha1.hexdigest()

        # pHash (DCT-based, 64-bit)
        img = Image.open(path).convert('L').resize((32, 32))
        pixels = list(img.getdata())

        SIZE = 8
        BLOCK = 4
        blocks = []
        for by in range(SIZE):
            for bx in range(SIZE):
                total = 0
                for dy in range(BLOCK):
                    for dx in range(BLOCK):
                        total += pixels[(by * BLOCK + dy) * 32 + (bx * BLOCK + dx)]
                blocks.append(total / (BLOCK * BLOCK))

        avg = sum(blocks) / len(blocks)
        phash = sum(1 << i for i, b in enumerate(blocks) if b > avg)

        return path_str, sha1_hex, phash

    except Exception as e:
        return path_str, None, None


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count('1')


def _collect_files(root: Path):
    seen = {}
    for p in root.rglob('*'):
        if p.suffix in _IMG_EXTS:
            key = str(p).lower()
            if key not in seen:
                seen[key] = str(p)
    return list(seen.values())


# Main

def main():
    parser = argparse.ArgumentParser(description='Find duplicate images')
    parser.add_argument('--root',      default='src/data/raw/plantvillage_full')
    parser.add_argument('--workers',   type=int, default=None)
    parser.add_argument('--threshold', type=int, default=8,
                        help='pHash Hamming distance threshold (0=exact only)')
    parser.add_argument('--out',       default='reports/duplicates_report.json')
    args = parser.parse_args()

    root = ROOT / args.root
    out  = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    n_workers = args.workers or mp.cpu_count()

    print(f'Root:    {root}')
    print(f'Workers: {n_workers}')
    print(f'pHash threshold: {args.threshold}')
    print()

    print('Scanning files...')
    files = _collect_files(root)
    print(f'Found {len(files):,} images')

    print(f'Computing hashes ({n_workers} workers)...')
    from tqdm import tqdm
    results = []
    with mp.Pool(n_workers) as pool:
        for r in tqdm(pool.imap_unordered(_compute_hashes, files, chunksize=64),
                      total=len(files), unit='img'):
            results.append(r)

    errors = [r[0] for r in results if r[1] is None]
    results = [(p, s, h) for p, s, h in results if s is not None]
    print(f'Errors: {len(errors)}  |  Processed: {len(results):,}')

    sha1_map = defaultdict(list)
    for path, sha1, _ in results:
        sha1_map[sha1].append(path)

    exact_groups = {h: paths for h, paths in sha1_map.items() if len(paths) > 1}
    n_exact = sum(len(v) - 1 for v in exact_groups.values())
    print(f'\nExact duplicates (SHA-1): {n_exact} files in {len(exact_groups)} groups')

    visual_groups = []
    if args.threshold > 0:
        print(f'Finding visual duplicates (pHash distance <= {args.threshold})...')
        hashes = [(path, phash) for path, _, phash in results]

        parent = {p: p for p, _ in hashes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            parent[find(x)] = find(y)

        hash_list = [(p, h) for p, h in hashes]
        for i in range(len(hash_list)):
            for j in range(i + 1, len(hash_list)):
                pi, hi = hash_list[i]
                pj, hj = hash_list[j]
                if _hamming(hi, hj) <= args.threshold:
                    union(pi, pj)

        groups = defaultdict(list)
        for p, _ in hash_list:
            groups[find(p)].append(p)

        visual_groups = [sorted(v) for v in groups.values() if len(v) > 1]
        exact_paths = set(p for paths in exact_groups.values() for p in paths)
        visual_only = [g for g in visual_groups
                       if not all(p in exact_paths for p in g)]
        n_visual = sum(len(g) - 1 for g in visual_only)
        print(f'Visual duplicates (pHash): {n_visual} files in {len(visual_only)} groups')
    else:
        visual_only = []

    report = {
        'root':            str(root),
        'total_files':     len(files),
        'processed':       len(results),
        'errors':          len(errors),
        'exact_duplicates': {
            'groups':      len(exact_groups),
            'extra_files': n_exact,
            'detail':      [sorted(v) for v in exact_groups.values()],
        },
        'visual_duplicates': {
            'threshold':   args.threshold,
            'groups':      len(visual_only),
            'extra_files': sum(len(g) - 1 for g in visual_only),
            'detail':      visual_only[:100],
        },
    }

    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f'\nReport saved: {out}')

    print(f'\n{"="*50}')
    print(f'Total images:          {len(files):>8,}')
    print(f'Exact duplicates:      {n_exact:>8,}')
    if args.threshold > 0:
        print(f'Visual near-dupes:     {sum(len(g)-1 for g in visual_only):>8,}')
    print(f'{"="*50}')


if __name__ == '__main__':
    mp.freeze_support()
    main()
