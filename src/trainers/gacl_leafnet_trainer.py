
from __future__ import annotations

import sys
import time
import random as _rnd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import TomatoConvNeXt

from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_ROOT, CKPT_S1, LEAFNET_TASKS,
    DTYPE, TEST_TF, TRAIN_TF, _IMG_EXTS,
    IMG_SIZE,
    _FlatDataset, _scan_leafnet_prefix, _assign_labels, _stratified_split,
    extract_features, evaluate_cil, _load_stage1_test_accuracy, _profile_inference,
)

FEAT_DIM    = 768   # ConvNeXt-Tiny pooler_output dim
RIDGE_LAMBDA = 1.0


class AnalyticClassifier:

    def __init__(self, feat_dim: int, n_classes: int, ridge: float = RIDGE_LAMBDA):
        self.feat_dim  = feat_dim
        self.n_classes = n_classes
        self.ridge     = ridge

        self.R = torch.zeros(feat_dim, feat_dim, dtype=torch.float64)   # A^T A
        self.Q = torch.zeros(feat_dim, n_classes, dtype=torch.float64)  # A^T Y

        self.W: Optional[torch.Tensor] = None

    def expand(self, n_new_classes: int) -> None:
        extra = torch.zeros(self.feat_dim, n_new_classes, dtype=torch.float64)
        self.Q          = torch.cat([self.Q, extra], dim=1)
        self.n_classes += n_new_classes

    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        A = features.double()                              # [N, D]
        Y = torch.zeros(len(labels), self.n_classes,
                        dtype=torch.float64)               # [N, C]
        Y.scatter_(1, labels.unsqueeze(1).long(), 1.0)    # one-hot

        self.R += A.T @ A                                  # [D, D]
        self.Q += A.T @ Y                                  # [D, C]

    def solve(self) -> torch.Tensor:
        reg = self.R + self.ridge * torch.eye(self.feat_dim, dtype=torch.float64)
        W   = torch.linalg.solve(reg, self.Q)          # [D, C]
        self.W = W.float()
        return self.W

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        assert self.W is not None, "Вызовите solve() перед predict()"
        return features.float() @ self.W                  # [B, C]

    @property
    def buffer_mb(self) -> float:
        return round((self.R.numel() + self.Q.numel()) * 8 / 1e6, 3)

    def state_dict(self) -> dict:
        return {
            'R':         self.R,
            'Q':         self.Q,
            'W':         self.W,
            'feat_dim':  self.feat_dim,
            'n_classes': self.n_classes,
            'ridge':     self.ridge,
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> 'AnalyticClassifier':
        obj = cls(d['feat_dim'], d['n_classes'], d['ridge'])
        obj.R = d['R']
        obj.Q = d['Q']
        obj.W = d.get('W')
        return obj


@torch.no_grad()
def evaluate_gacl(
    model:      TomatoConvNeXt,
    clf:        AnalyticClassifier,
    samples:    List[Tuple[str, int]],
    device:     str,
    batch_size: int = 64,
) -> float:
    if not samples:
        return 0.0

    loader = DataLoader(
        _FlatDataset(samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    correct = total = 0
    use_autocast = _HAS_IPEX and device == 'xpu'

    feat_list: List[torch.Tensor] = []

    def _hook(module, inp, out):
        feat_list.append(inp[0].detach().float().cpu())

    handle = model.model.classifier.register_forward_hook(_hook)

    for imgs, labels in loader:
        imgs_dev = imgs.to(device)
        feat_list.clear()
        if use_autocast:
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                _ = model(imgs_dev)
        else:
            _ = model(imgs_dev.to(DTYPE))

        feats  = feat_list[0]                    # [B, D]
        logits = clf.predict(feats)              # [B, C]
        preds  = logits.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total   += len(labels)

    handle.remove()
    return 100.0 * correct / total if total > 0 else 0.0


# Inference profiling (GACL: backbone + matmul)

def _profile_inference_gacl(
    model:  TomatoConvNeXt,
    clf:    AnalyticClassifier,
    device: str,
    n_warmup: int = 10,
    n_timed:  int = 50,
) -> dict:
    model.eval()
    W          = clf.W.to(device)
    dummy_b1   = torch.zeros(1,  3, IMG_SIZE, IMG_SIZE, dtype=DTYPE, device=device)
    dummy_b32  = torch.zeros(32, 3, IMG_SIZE, IMG_SIZE, dtype=DTYPE, device=device)

    def _sync():
        if device == 'xpu' and hasattr(torch, 'xpu'):
            torch.xpu.synchronize()
        elif device == 'cuda':
            torch.cuda.synchronize()

    feat_list = []

    def _hook(module, inp, out):
        feat_list.append(inp[0])

    handle = model.model.classifier.register_forward_hook(_hook)

    def _bench(x: torch.Tensor) -> float:
        with torch.no_grad(), torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            for _ in range(n_warmup):
                feat_list.clear()
                model(x)
                feat_list[0].float() @ W
            _sync()
            times = []
            for _ in range(n_timed):
                t0 = time.perf_counter()
                feat_list.clear()
                model(x)
                feat_list[0].float() @ W
                _sync()
                times.append((time.perf_counter() - t0) * 1000)
        return sum(times) / len(times)

    ms_b1  = _bench(dummy_b1)
    ms_b32 = _bench(dummy_b32) / 32

    handle.remove()
    return {'ms_b1': round(ms_b1, 3), 'ms_b32': round(ms_b32, 3)}


def run_gacl_leafnet(
    run_id:       int,
    seed:         int,
    ridge:        float      = RIDGE_LAMBDA,
    batch_size:   int        = 64,
    device:       str        = 'xpu',
    save_dir:     Optional[Path] = None,
    resume:       bool       = False,
    imagenet_only: bool      = False,
) -> dict:
    torch.manual_seed(seed)
    _rnd.seed(seed)
    t0_run = time.time()

    T = len(LEAFNET_TASKS)

    _ckpt_base   = Path(save_dir) if save_dir else ROOT / 'checkpoints' / 'cil_leafnet_gacl'
    run_ckpt_dir = _ckpt_base / f'run_{run_id:02d}'
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_path  = run_ckpt_dir / 'gacl_resume.pt'

    le = IncrementalLabelEncoder(normalize=False)

    print(f'\n[Run {run_id}] Stage 1: scanning Tomato__ classes...')
    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, ['Tomato__'])
    if not tomato_raw:
        raise RuntimeError(f'No Tomato__ classes found in {LEAFNET_ROOT}.')

    tomato_classes = sorted({cls for _, cls in tomato_raw})
    le.fit_new(tomato_classes)
    n_tomato = len(tomato_classes)

    if imagenet_only:
        model = TomatoConvNeXt(num_classes=n_tomato, pretrained=True)
        model = model.to(device)
        model.model.convnext.requires_grad_(False)
        print('[ImageNet] Loaded pretrained ConvNeXt-Tiny (no Stage-1)')
    else:
        ckpt_candidates = sorted(CKPT_S1.glob('*_best.pth'))
        if not ckpt_candidates:
            ckpt_candidates = sorted(CKPT_S1.glob('*.pth'))
        if not ckpt_candidates:
            raise FileNotFoundError(f'Stage-1 checkpoint not found in {CKPT_S1}')
        ckpt_path = ckpt_candidates[-1]
        print(f'[Stage-1] Loading: {ckpt_path}')
        ckpt  = torch.load(str(ckpt_path), map_location='cpu')
        state = ckpt.get('model_state_dict', ckpt)
        model = TomatoConvNeXt(num_classes=n_tomato, pretrained=False)
        model_state = model.state_dict()
        filtered = {k: v for k, v in state.items()
                    if k in model_state and v.shape == model_state[k].shape}
        model.load_state_dict(filtered, strict=False)
        model = model.to(device)
        model.model.convnext.requires_grad_(False)
        print(f'[OK] Backbone frozen ({len(filtered)} tensors matched)')

    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _tmp = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=_tmp, dtype=DTYPE)
        del _tmp
        model.model.convnext.requires_grad_(False)
        print('[OK] IPEX optimize applied (backbone re-frozen)')

    clf = AnalyticClassifier(feat_dim=FEAT_DIM, n_classes=n_tomato, ridge=ridge)

    task_names:      List[str]            = []
    task_test_cache: Dict[int, List]      = {}
    task_times:      Dict[str, float]     = {}
    T_total = T + 1
    R = [[None] * T_total for _ in range(T_total)]

    n_completed = 0
    _rs: dict = {}

    if resume and resume_path.exists():
        print(f'\n[Resume] Loading from {resume_path}')
        _rs = torch.load(str(resume_path), map_location='cpu', weights_only=False)

        le_s = _rs['le']
        le.class_to_idx   = le_s['class_to_idx']
        le.idx_to_class   = {int(k): v for k, v in le_s['idx_to_class'].items()}
        le.num_classes    = le_s['num_classes']
        le.task_class_ids = le_s['task_class_ids']
        le.normalize      = le_s['normalize']

        task_names      = list(_rs['task_names'])
        task_test_cache = {int(k): v for k, v in _rs['task_test_cache'].items()}

        saved_R = _rs['R']
        for i in range(min(len(saved_R), T_total)):
            for j in range(min(len(saved_R[i]), T_total)):
                R[i][j] = saved_R[i][j]

        n_completed = int(_rs['n_completed'])
        clf = AnalyticClassifier.from_state_dict(_rs['clf'])
        print(f'  Tasks completed: {n_completed}/{T_total}')
    elif resume:
        print(f'\n[Resume] No checkpoint at {resume_path} — starting fresh')

    def _save_state(completed: int) -> None:
        torch.save({
            'run_id':     run_id,
            'seed':       seed,
            'le': {
                'normalize':      le.normalize,
                'class_to_idx':   le.class_to_idx,
                'idx_to_class':   {str(k): v for k, v in le.idx_to_class.items()},
                'num_classes':    le.num_classes,
                'task_class_ids': le.task_class_ids,
            },
            'task_names':      list(task_names),
            'task_test_cache': {str(k): v for k, v in task_test_cache.items()},
            'R':               [[R[i][j] for j in range(T_total)] for i in range(T_total)],
            'n_completed':     completed,
            'clf':             clf.state_dict(),
        }, resume_path)

    use_autocast = _HAS_IPEX and device == 'xpu'

    if n_completed == 0:
        print(f'\n[Run {run_id}] Task 0 (Tomato): extracting features...')
        tomato_labeled = _assign_labels(tomato_raw, le)
        tomato_train, _, tomato_test = _stratified_split(tomato_labeled, seed=seed)

        feats, labels = extract_features(
            model, tomato_train, device, batch_size=batch_size,
            use_autocast=use_autocast,
        )
        print(f'  Tomato features: {feats.shape}')

        clf.update(feats, labels)
        clf.solve()

        task_names.append('Tomato')
        task_test_cache[0] = tomato_test

    # R[0][0]
    if imagenet_only:
        r00 = evaluate_gacl(model, clf, task_test_cache[0], device)
        print(f'  R[0][0] (Tomato, ImageNet backbone): {r00:.2f}%')
    else:
        r00 = _load_stage1_test_accuracy(CKPT_S1)
        print(f'  R[0][0] (Tomato @ Stage-1): {r00:.2f}%')
    R[0][0] = round(r00, 3)

    if n_completed == 0:
        _save_state(0)

    for t, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        r_idx = t + 1

        if r_idx <= n_completed:
            print(f'[Resume] Task {r_idx} ({task_name}) already completed, skipping')
            if task_name not in task_names:
                task_names.append(task_name)
            continue

        t_task_start = time.time()
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        if not raw:
            print(f'[WARN] Task {r_idx} ({task_name}): no images found, skipping')
            task_names.append(task_name)
            continue

        task_classes = sorted({cls for _, cls in raw})
        if len(le.task_class_ids) <= r_idx:
            le.fit_new(task_classes)

        labeled = _assign_labels(raw, le)
        train_raw, _, test_raw = _stratified_split(labeled, seed=seed)

        task_class_ids = le.get_task_classes(r_idx)
        n_new          = le.n_new_for_last_task()

        task_test_cache[r_idx] = test_raw
        task_names.append(task_name)

        print(f'\n[Run {run_id}] Task {r_idx}/{T}: {task_name}  '
              f'(n_new={n_new}, total={le.num_classes}, prefixes={prefixes})')
        print(f'  train={len(train_raw)}, test={len(test_raw)}, '
              f'task_ids={task_class_ids}')

        if n_new > 0:
            clf.expand(n_new)

        print(f'  Extracting features...')
        feats, labels = extract_features(
            model, train_raw, device, batch_size=batch_size,
            use_autocast=use_autocast,
        )
        print(f'  Features: {feats.shape}')

        clf.update(feats, labels)
        W = clf.solve()
        print(f'  W shape: {W.shape}  Buffer: {clf.buffer_mb} MB')

        for i in range(r_idx + 1):
            acc = evaluate_gacl(model, clf, task_test_cache[i], device)
            R[i][r_idx] = round(acc, 3)
            print(f'  R[{i}][{r_idx}] ({task_names[i]}): {acc:.2f}%')

        task_times[task_name] = round(time.time() - t_task_start, 1)

        torch.save({
            'clf_state':     clf.state_dict(),
            'task':          r_idx,
            'task_name':     task_name,
            'run_id':        run_id,
            'seed':          seed,
            'num_classes':   le.num_classes,
            'task_class_ids': le.task_class_ids,
        }, run_ckpt_dir / f'task{r_idx:02d}_{task_name.lower()}.pth')

        _save_state(r_idx)

    T_done = len(task_names)

    final_accs = {
        task_names[i]: R[i][T_done - 1]
        for i in range(T_done)
        if R[i][T_done - 1] is not None
    }
    avg_acc = sum(final_accs.values()) / len(final_accs) if final_accs else 0.0

    bwt_vals = []
    for i in range(1, T_done - 1):
        if R[i][i] is not None and R[i][T_done - 1] is not None and R[i][i] >= 0:
            bwt_vals.append(R[i][T_done - 1] - R[i][i])
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    # Forgetting
    forgetting_per_task: Dict[str, float] = {}
    forgetting_vals = []
    for i in range(T_done - 1):
        t_start = 1 if i == 0 else i
        valid = [R[i][t] for t in range(t_start, T_done) if R[i][t] is not None]
        if not valid:
            continue
        best  = max(valid)
        final = R[i][T_done - 1]
        if final is not None:
            f_i = best - final
            forgetting_per_task[task_names[i]] = round(f_i, 3)
            forgetting_vals.append(f_i)
    avg_forgetting = sum(forgetting_vals) / len(forgetting_vals) if forgetting_vals else 0.0

    # Plasticity: R[t][t]
    plasticity_per_task = {
        task_names[i]: R[i][i]
        for i in range(T_done)
        if R[i][i] is not None
    }

    elapsed = time.time() - t0_run

    # Inference profiling
    print(f'  Profiling inference latency...')
    infer_profile = _profile_inference_gacl(model, clf, device)

    # Model + buffer stats
    backbone_params = sum(p.numel() for p in model.model.convnext.parameters())
    clf_params      = clf.R.numel() + clf.Q.numel()  # number of float64 elements

    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:.2f}%  Forgetting={avg_forgetting:.2f}%')
    print(f'  Buffer: {clf.buffer_mb} MB (fixed)  '
          f'Inference: b1={infer_profile["ms_b1"]:.1f}ms  '
          f'b32={infer_profile["ms_b32"]:.2f}ms/img')

    return {
        'run_id':                 run_id,
        'seed':                   seed,
        'method':                 'gacl_leafnet',
        'ridge':                  ridge,
        'device':                 device,
        'elapsed_s':              round(elapsed, 1),
        'accuracy':               final_accs,
        'avg_acc':                round(avg_acc, 5),
        'bwt':                    round(bwt, 3),
        'forgetting':             {k: round(v, 3) for k, v in forgetting_per_task.items()},
        'avg_forgetting':         round(avg_forgetting, 3),
        'plasticity_per_task':    plasticity_per_task,
        'training_time_per_task': task_times,
        'inference_ms_b1':        infer_profile['ms_b1'],
        'inference_ms_b32':       infer_profile['ms_b32'],
        'buffer_mb':              clf.buffer_mb,
        'backbone_params':        backbone_params,
        'clf_params':             clf_params,
        'num_classes':            le.num_classes,
        'task_names':             task_names,
        'task_class_ids':         le.task_class_ids,
        'R_matrix':               [[R[i][j] for j in range(T_done)] for i in range(T_done)],
    }
