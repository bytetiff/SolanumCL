
from __future__ import annotations

import sys
import time
import random as _rnd
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'mammoth_integration'))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import TomatoConvNeXt
from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_ROOT, CKPT_S1, LEAFNET_TASKS,
    DTYPE, TEST_TF, TRAIN_TF, _IMG_EXTS, IMG_SIZE,
    _scan_leafnet_prefix, _stratified_split, _assign_labels, _FlatDataset,
)
from ease_convnext import (
    TaskAdapterSet,
    register_adapter_hooks,
    remove_hooks,
)

CKPT_CIL = ROOT / 'checkpoints' / 'cil_leafnet_ease'

ADAPT_STAGES = (2, 3)
BOTTLENECK   = 64
FEAT_DIM     = 768      # ConvNeXt-Tiny pooler_output dim


def _load_base_model(
    device: str,
    n_tomato_classes: int,
    imagenet_only: bool = False,
) -> TomatoConvNeXt:
    if imagenet_only:
        model = TomatoConvNeXt(
            num_classes=n_tomato_classes, pretrained=True, cosine_head=False
        )
        model = model.to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        print('[ImageNet] Loaded pretrained ConvNeXt-Tiny (no Stage-1), all params frozen')
        return model

    ckpt_candidates = list(CKPT_S1.glob('*_best.pth'))
    if not ckpt_candidates:
        ckpt_candidates = list(CKPT_S1.glob('*.pth'))
    if not ckpt_candidates:
        raise FileNotFoundError(
            f'Stage-1 checkpoint not found in {CKPT_S1}.\n'
            f'Run: python scripts/train/train_stage1.py '
            f'--config configs/stage1_tomato_leafnet.yaml'
        )
    ckpt_path = sorted(ckpt_candidates)[-1]
    print(f'[Stage-1] Loading: {ckpt_path}')

    model = TomatoConvNeXt(
        num_classes=n_tomato_classes, pretrained=False, cosine_head=False
    )
    ckpt  = torch.load(str(ckpt_path), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)

    model_state = model.state_dict()
    filtered = {
        k: v for k, v in state.items()
        if k in model_state and v.shape == model_state[k].shape
    }
    model.load_state_dict(filtered, strict=False)
    model = model.to(device)

    for p in model.parameters():
        p.requires_grad_(False)

    print(f'[OK] Backbone frozen ({len(filtered)} tensors matched)')
    return model


def _load_stage1_val_accuracy(ckpt_dir: Path) -> float:
    candidates = list(ckpt_dir.glob('*_best.pth'))
    if not candidates:
        return -1.0
    ckpt = torch.load(str(sorted(candidates)[-1]), map_location='cpu')
    acc = ckpt.get('best_val_metric',
          ckpt.get('metrics', {}).get('accuracy', -1.0))
    return float(acc) if acc is not None and float(acc) >= 0 else -1.0


@torch.no_grad()
def _extract_pooler_output(
    model:       TomatoConvNeXt,
    adapter_set: TaskAdapterSet,
    samples:     List[Tuple[str, int]],
    device:      str,
    batch_size:  int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)
    loader = DataLoader(
        _FlatDataset(samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    adapter_set.eval()

    feat_list:  List[torch.Tensor] = []
    label_list: List[int]          = []

    for imgs, labels in loader:
        imgs = imgs.to(device)
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            out = model.model.convnext(pixel_values=imgs)
        feat_list.append(out.pooler_output.detach().float().cpu())
        label_list.extend(labels.tolist())

    remove_hooks(hooks)
    return (
        torch.cat(feat_list),
        torch.tensor(label_list, dtype=torch.long),
    )


def _compute_prototypes(
    model:         TomatoConvNeXt,
    adapter_set:   TaskAdapterSet,
    samples:       List[Tuple[str, int]],
    task_class_ids: List[int],
    device:        str,
    batch_size:    int = 64,
) -> Dict[int, torch.Tensor]:
    feats, labels = _extract_pooler_output(
        model, adapter_set, samples, device, batch_size
    )

    by_class: Dict[int, List[torch.Tensor]] = defaultdict(list)
    for f, l in zip(feats, labels.tolist()):
        by_class[l].append(f)

    prototypes = {}
    for class_id in task_class_ids:
        if class_id in by_class:
            mean_feat = torch.stack(by_class[class_id]).mean(0)
            prototypes[class_id] = F.normalize(mean_feat, dim=0)

    return prototypes


@torch.no_grad()
def _evaluate_cil_ncm(
    model:             TomatoConvNeXt,
    test_samples:      List[Tuple[str, int]],
    task_adapter_sets: List[TaskAdapterSet],
    task_prototypes:   List[Dict[int, torch.Tensor]],
    device:            str,
    batch_size:        int = 64,
) -> float:
    if not test_samples:
        return 0.0

    N = len(test_samples)
    best_sims  = torch.full((N,), float('-inf'))
    best_preds = torch.zeros(N, dtype=torch.long)
    all_labels = torch.zeros(N, dtype=torch.long)

    proto_data = []
    for protos in task_prototypes:
        if not protos:
            proto_data.append(None)
            continue
        class_ids    = sorted(protos.keys())
        proto_matrix = torch.stack([protos[c] for c in class_ids]).float()  # [K, 768]
        proto_data.append((class_ids, proto_matrix))

    model.eval()
    loader = DataLoader(
        _FlatDataset(test_samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )

    offset = 0
    for imgs, labels in loader:
        bsz = imgs.shape[0]
        all_labels[offset:offset + bsz] = labels

        batch_best_sims  = torch.full((bsz,), float('-inf'))
        batch_best_preds = torch.zeros(bsz, dtype=torch.long)

        for adapter_set, pd in zip(task_adapter_sets, proto_data):
            if pd is None:
                continue
            class_ids, proto_matrix = pd

            hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)
            adapter_set.eval()
            try:
                batch_dev = imgs.to(device)
                with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                    out = model.model.convnext(pixel_values=batch_dev)
                feat = F.normalize(out.pooler_output.float(), dim=1).cpu()  # [bsz, 768]
            finally:
                remove_hooks(hooks)

            sims             = feat @ proto_matrix.T              # [bsz, K]
            best_sim_t, bidx = sims.max(dim=1)
            best_class_t     = torch.tensor([class_ids[i] for i in bidx.tolist()])

            mask = best_sim_t > batch_best_sims
            batch_best_sims[mask]  = best_sim_t[mask]
            batch_best_preds[mask] = best_class_t[mask]

        best_sims[offset:offset + bsz]  = batch_best_sims
        best_preds[offset:offset + bsz] = batch_best_preds
        offset += bsz

    correct = (best_preds == all_labels).sum().item()
    return 100.0 * correct / N if N > 0 else 0.0


# Inference profiling

def _profile_inference_ease(
    model:             TomatoConvNeXt,
    task_adapter_sets: list,
    task_prototypes:   list,
    device:            str,
    n_warmup:          int = 10,
    n_timed:           int = 50,
) -> dict:
    """
    Latency benchmark for EASE: ms/image at batch=1 and batch=32.
    Simulates the full NCM inference pipeline (T adapter passes + cosine NCM).
    Latency scales linearly with the number of tasks T.
    """
    model.eval()

    def _sync():
        if device == 'xpu' and hasattr(torch, 'xpu'):
            torch.xpu.synchronize()
        elif device == 'cuda':
            torch.cuda.synchronize()

    @torch.no_grad()
    def _single_ncm(batch_size: int):
        dummy = torch.zeros(batch_size, 3, IMG_SIZE, IMG_SIZE, dtype=DTYPE, device=device)
        for adapter_set, protos in zip(task_adapter_sets, task_prototypes):
            if not protos:
                continue
            hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)
            try:
                with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                    out  = model.model.convnext(pixel_values=dummy)
                feat = F.normalize(out.pooler_output.float(), dim=1)
            finally:
                remove_hooks(hooks)
            cids = sorted(protos.keys())
            pm   = torch.stack([protos[c] for c in cids]).float().to(device)
            _sim = (feat @ pm.T)

    def _bench(batch_size: int) -> float:
        for _ in range(n_warmup):
            _single_ncm(batch_size)
        _sync()
        times = []
        for _ in range(n_timed):
            t0 = time.perf_counter()
            _single_ncm(batch_size)
            _sync()
            times.append((time.perf_counter() - t0) * 1000)
        return sum(times) / len(times)

    ms_b1  = _bench(1)
    ms_b32 = _bench(32) / 32   # per-image latency in batch of 32

    return {
        'ms_b1':  round(ms_b1,  3),
        'ms_b32': round(ms_b32, 3),
    }


def _train_task_ease(
    model:          TomatoConvNeXt,
    adapter_set:    TaskAdapterSet,
    train_samples:  List[Tuple[str, int]],
    task_class_ids: List[int],
    n_epochs:       int,
    batch_size:     int,
    lr:             float,
    device:         str,
    start_epoch:    int                = 0,
    opt_state:      Optional[dict]    = None,
    head_state:     Optional[dict]    = None,
    on_epoch_end:   Optional[callable] = None,
) -> None:
    if n_epochs == 0 or start_epoch >= n_epochs:
        return

    n_local = len(task_class_ids)
    global_to_local = {gid: i for i, gid in enumerate(sorted(task_class_ids))}

    task_head = nn.Linear(FEAT_DIM, n_local).to(device)
    if head_state is not None:
        task_head.load_state_dict(
            {k: v.to(device) for k, v in head_state.items()}
        )
    else:
        nn.init.xavier_uniform_(task_head.weight)
        nn.init.zeros_(task_head.bias)

    optimizer = torch.optim.AdamW(
        list(adapter_set.parameters()) + list(task_head.parameters()),
        lr=lr, weight_decay=0.01,
    )
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-6,
    )
    for _ in range(start_epoch):
        scheduler.step()

    hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)

    loader = DataLoader(
        _FlatDataset(train_samples, TRAIN_TF),
        batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False,
    )

    try:
        for epoch in range(start_epoch + 1, n_epochs + 1):
            model.eval()
            adapter_set.train()
            task_head.train()

            total_loss = correct = total = 0

            for imgs, global_labels in loader:
                imgs = imgs.to(device)
                local_labels = torch.tensor(
                    [global_to_local[g.item()] for g in global_labels],
                    dtype=torch.long, device=device,
                )

                optimizer.zero_grad()

                with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                    out    = model.model.convnext(pixel_values=imgs)
                    feats  = out.pooler_output
                    logits = task_head(feats.float())
                    loss   = F.cross_entropy(logits, local_labels)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(adapter_set.parameters()) + list(task_head.parameters()), 1.0
                )
                optimizer.step()

                total_loss += loss.item()
                preds    = logits.detach().argmax(dim=1)
                correct += (preds == local_labels).sum().item()
                total   += len(local_labels)

            scheduler.step()
            avg_loss = total_loss / max(len(loader), 1)
            acc      = 100.0 * correct / max(total, 1)
            if epoch % 5 == 0 or epoch == n_epochs:
                print(f'  Epoch {epoch:3d}/{n_epochs}  loss={avg_loss:.4f}  acc={acc:.1f}%')

            if on_epoch_end is not None:
                on_epoch_end(
                    epoch,
                    {k: v.cpu() for k, v in adapter_set.state_dict().items()},
                    {k: v.cpu() for k, v in task_head.state_dict().items()},
                    optimizer.state_dict(),
                )
    finally:
        remove_hooks(hooks)
        del task_head


def run_ease_leafnet(
    run_id:        int,
    seed:          int,
    n_epochs:      int   = 10,
    batch_size:    int   = 64,
    lr:            float = 3e-4,
    device:        str   = 'xpu',
    bottleneck:    int   = BOTTLENECK,
    adapt_stages:  tuple = ADAPT_STAGES,
    save_dir:      Optional[Path] = None,
    resume:        bool  = False,
    imagenet_only: bool  = False,
) -> dict:
    torch.manual_seed(seed)
    _rnd.seed(seed)
    t0_run = time.time()

    T = len(LEAFNET_TASKS)

    _ckpt_base   = Path(save_dir) if save_dir else CKPT_CIL
    run_ckpt_dir = _ckpt_base / f'run_{run_id:02d}'
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resume_path  = run_ckpt_dir / 'ease_resume.pt'

    le = IncrementalLabelEncoder(normalize=False)

    T_total = T + 1
    R: List[List] = [[None] * T_total for _ in range(T_total)]

    task_adapter_sets: List[TaskAdapterSet]          = []
    task_prototypes:   List[Dict[int, torch.Tensor]] = []
    task_names:        List[str]                     = []
    task_test_cache:   Dict[int, List]               = {}
    task_times:        Dict[str, float]              = {}

    n_completed = 0
    _partial:  dict = {}
    _rs:       dict = {}

    if resume and resume_path.exists():
        print(f'[Resume] Loading from {resume_path}')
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
        _partial    = dict(_rs.get('partial') or {})

        print(f'  Tasks completed: {n_completed}/{T_total}')
        if _partial:
            print(f'  Partial: task={_partial.get("task_name")}  '
                  f'epoch={_partial.get("epoch", 0)}/{n_epochs}')
    elif resume:
        print(f'[Resume] No checkpoint at {resume_path} — starting fresh')


    def _save_state(partial_info: Optional[dict] = None) -> None:
        s: dict = {
            'run_id':     run_id,
            'seed':       seed,
            'hyperparams': {
                'n_epochs': n_epochs, 'batch_size': batch_size,
                'lr': lr, 'bottleneck': bottleneck,
                'adapt_stages': list(adapt_stages),
            },
            'le': {
                'normalize':      le.normalize,
                'class_to_idx':   le.class_to_idx,
                'idx_to_class':   {str(k): v for k, v in le.idx_to_class.items()},
                'num_classes':    le.num_classes,
                'task_class_ids': le.task_class_ids,
            },
            'task_names':       list(task_names),
            'task_test_cache':  {str(k): v for k, v in task_test_cache.items()},
            'R':                [[R[i][j] for j in range(T_total)] for i in range(T_total)],
            'adapter_states':   [a.state_dict() for a in task_adapter_sets],
            'prototype_states': [
                {k: v.cpu() for k, v in p.items()} for p in task_prototypes
            ],
            'n_completed':      len(task_adapter_sets),
        }
        if partial_info and partial_info.get('epoch'):
            s['partial'] = partial_info
        torch.save(s, resume_path)

    _curr_partial: dict = {}

    def _on_epoch_end(
        epoch: int,
        adapter_state_cpu: dict,
        head_state_cpu: dict,
        opt_state: dict,
    ) -> None:
        _curr_partial['epoch']         = epoch
        _curr_partial['adapter_state'] = adapter_state_cpu
        _curr_partial['head_state']    = head_state_cpu
        _curr_partial['opt_state']     = opt_state

    print(f'\n[Run {run_id}] Scanning Tomato__ classes...')
    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, ['Tomato__'])
    if not tomato_raw:
        raise RuntimeError(
            f'No Tomato__ classes found in {LEAFNET_ROOT}.\n'
            f'Check: {LEAFNET_ROOT}'
        )
    tomato_classes = sorted({cls for _, cls in tomato_raw})
    n_tomato = len(tomato_classes)

    model = _load_base_model(device, n_tomato_classes=n_tomato, imagenet_only=imagenet_only)

    if _HAS_IPEX and device == 'xpu':
        _tmp_opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=_tmp_opt, dtype=DTYPE)
        del _tmp_opt
        for p in model.parameters():
            p.requires_grad_(False)
        print('[OK] IPEX optimize applied (backbone re-frozen)')

    if n_completed > 0 and _rs:
        for a_st, p_st in zip(_rs['adapter_states'], _rs['prototype_states']):
            a = TaskAdapterSet(adapt_stages, bottleneck).to(device)
            a.load_state_dict(a_st)
            a.eval()
            task_adapter_sets.append(a)
            task_prototypes.append({int(k): v.cpu() for k, v in p_st.items()})
        print(f'[Resume] Restored {n_completed} adapters + prototypes')

    if n_completed == 0:
        print(f'\n[Run {run_id}] Task 0: Tomato ({n_tomato} classes)')

        if len(le.task_class_ids) == 0:
            le.fit_new(tomato_classes)
        tomato_class_ids = le.task_class_ids[0]
        print(f'  Tomato classes ({n_tomato}): {tomato_classes}')

        tomato_labeled             = _assign_labels(tomato_raw, le)
        tomato_train, _, tomato_test = _stratified_split(tomato_labeled, seed=seed)

        if not task_names:
            task_names.append('Tomato')
        if 0 not in task_test_cache:
            task_test_cache[0] = tomato_test

        adapter_t0 = TaskAdapterSet(adapt_stages, bottleneck).to(device)
        print(f'  Adapter params: {adapter_t0.n_params():,}  (backbone frozen)')

        start_ep = 0
        opt_st = head_st = None
        if _partial.get('r_idx') == 0:
            adapter_t0.load_state_dict(
                {k: v.to(device) for k, v in _partial['adapter_state'].items()}
            )
            opt_st   = _partial.get('opt_state')
            head_st  = _partial.get('head_state')
            start_ep = int(_partial.get('epoch', 0))
            _partial.clear()
            print(f'  Resuming Tomato from epoch {start_ep + 1}/{n_epochs}')

        _curr_partial.clear()
        _curr_partial.update({'r_idx': 0, 'task_name': 'Tomato'})

        try:
            _train_task_ease(
                model, adapter_t0, tomato_train, tomato_class_ids,
                n_epochs=n_epochs, batch_size=batch_size, lr=lr, device=device,
                start_epoch=start_ep, opt_state=opt_st, head_state=head_st,
                on_epoch_end=_on_epoch_end,
            )
        except KeyboardInterrupt:
            _save_state(partial_info=_curr_partial)
            print(f'\n[Interrupted] State saved → {resume_path}')
            print(f'To resume: run the same command with --resume')
            raise

        protos_t0 = _compute_prototypes(
            model, adapter_t0, tomato_train, tomato_class_ids, device, batch_size,
        )
        print(f'  Prototypes: {len(protos_t0)} classes')

        task_adapter_sets.append(adapter_t0)
        task_prototypes.append(protos_t0)

        r00 = _evaluate_cil_ncm(
            model, tomato_test, task_adapter_sets, task_prototypes, device, batch_size,
        )
        R[0][0] = round(r00, 3)
        print(f'  R[0][0] (Tomato): {r00:.2f}%')

        _save_state()

    for t, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        r_idx = t + 1

        if r_idx < n_completed:
            continue

        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        if not raw:
            print(f'[WARN] Task {r_idx} ({task_name}): no images found, skipping')
            for i in range(r_idx + 1):
                R[i][r_idx] = R[i][r_idx - 1] if r_idx > 0 else 0.0
            continue

        task_classes = sorted({cls for _, cls in raw})

        if len(le.task_class_ids) <= r_idx:
            le.fit_new(task_classes)
        task_class_ids = le.get_task_classes(r_idx)
        n_new          = le.n_new_for_last_task()

        labeled = _assign_labels(raw, le)
        train_raw, _, test_raw = _stratified_split(labeled, seed=seed)

        if len(task_names) <= r_idx:
            task_names.append(task_name)
        if r_idx not in task_test_cache:
            task_test_cache[r_idx] = test_raw

        t_task_start = time.time()
        print(f'\n[Run {run_id}] Task {r_idx}/{T}: {task_name}  '
              f'(n_new={n_new}, total={le.num_classes}, prefixes={prefixes})')
        print(f'  train={len(train_raw)}, test={len(test_raw)}, '
              f'task_ids={task_class_ids}')

        adapter_t = TaskAdapterSet(adapt_stages, bottleneck).to(device)
        print(f'  Adapter params: {adapter_t.n_params():,}')

        start_ep = 0
        opt_st = head_st = None
        if _partial.get('r_idx') == r_idx:
            adapter_t.load_state_dict(
                {k: v.to(device) for k, v in _partial['adapter_state'].items()}
            )
            opt_st   = _partial.get('opt_state')
            head_st  = _partial.get('head_state')
            start_ep = int(_partial.get('epoch', 0))
            _partial.clear()
            print(f'  Resuming {task_name} from epoch {start_ep + 1}/{n_epochs}')

        _curr_partial.clear()
        _curr_partial.update({'r_idx': r_idx, 'task_name': task_name})

        try:
            _train_task_ease(
                model, adapter_t, train_raw, task_class_ids,
                n_epochs=n_epochs, batch_size=batch_size, lr=lr, device=device,
                start_epoch=start_ep, opt_state=opt_st, head_state=head_st,
                on_epoch_end=_on_epoch_end,
            )
        except KeyboardInterrupt:
            _save_state(partial_info=_curr_partial)
            print(f'\n[Interrupted] State saved → {resume_path}')
            print(f'To resume: run the same command with --resume')
            raise

        protos_t = _compute_prototypes(
            model, adapter_t, train_raw, task_class_ids, device, batch_size,
        )
        print(f'  Prototypes: {len(protos_t)} classes')

        task_adapter_sets.append(adapter_t)
        task_prototypes.append(protos_t)

        for i in range(r_idx + 1):
            acc = _evaluate_cil_ncm(
                model, task_test_cache[i],
                task_adapter_sets, task_prototypes,
                device, batch_size,
            )
            R[i][r_idx] = round(acc, 3)
            print(f'  R[{i}][{r_idx}] ({task_names[i]}): {acc:.2f}%')

        task_times[task_name] = round(time.time() - t_task_start, 1)

        torch.save({
            'adapter_state_dict': adapter_t.state_dict(),
            'prototypes':         {k: v.cpu() for k, v in protos_t.items()},
            'task':               r_idx,
            'task_name':          task_name,
            'run_id':             run_id,
            'seed':               seed,
            'num_classes':        le.num_classes,
        }, run_ckpt_dir / f'task{r_idx:02d}_{task_name.lower()}.pth')

        _save_state()

    T_done = len(task_names)

    final_accs = {
        task_names[i]: R[i][T_done - 1]
        for i in range(T_done)
        if R[i][T_done - 1] is not None
    }
    avg_acc = sum(final_accs.values()) / len(final_accs) if final_accs else 0.0

    bwt_vals = []
    for i in range(T_done - 1):
        if R[i][i] is not None and R[i][T_done - 1] is not None and R[i][i] >= 0:
            bwt_vals.append(R[i][T_done - 1] - R[i][i])
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    # Forgetting: F_i = max(R[i][t], t=i..T-1) - R[i][T-1]
    forgetting_per_task: Dict[str, float] = {}
    forgetting_vals = []
    for i in range(T_done - 1):
        valid = [R[i][t] for t in range(i, T_done) if R[i][t] is not None]
        if not valid:
            continue
        best  = max(valid)
        final = R[i][T_done - 1]
        if final is not None:
            f_i = best - final
            forgetting_per_task[task_names[i]] = round(f_i, 3)
            forgetting_vals.append(f_i)
    avg_forgetting = sum(forgetting_vals) / len(forgetting_vals) if forgetting_vals else 0.0

    elapsed = time.time() - t0_run


    plasticity_per_task = {
        task_names[i]: R[i][i]
        for i in range(T_done)
        if R[i][i] is not None
    }

    print(f'  Profiling inference latency ({len(task_adapter_sets)} adapters)...')
    infer_profile = _profile_inference_ease(
        model, task_adapter_sets, task_prototypes, device
    )

    # Adapter stats
    adapter_per_task = task_adapter_sets[0].n_params() if task_adapter_sets else 0
    adapter_total    = adapter_per_task * len(task_adapter_sets)
    adapter_mb       = round(adapter_total * 2 / 1e6, 3)  # BF16 = 2 bytes

    # Model params
    backbone_params = sum(p.numel() for p in model.model.convnext.parameters())

    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:.2f}%  '
          f'Forgetting={avg_forgetting:.2f}%  '
          f'Classes={le.num_classes}  Adapters={len(task_adapter_sets)}')
    print(f'  Inference b1={infer_profile["ms_b1"]:.1f}ms  '
          f'b32={infer_profile["ms_b32"]:.3f}ms/img  '
          f'Adapter total={adapter_total:,} params ({adapter_mb} MB)')

    return {
        'run_id':                  run_id,
        'seed':                    seed,
        'method':                  'ease_leafnet',
        'bottleneck':              bottleneck,
        'adapt_stages':            list(adapt_stages),
        'n_epochs':                n_epochs,
        'device':                  device,
        'elapsed_s':               round(elapsed, 1),
        'accuracy':                final_accs,
        'avg_acc':                 round(avg_acc, 5),
        'bwt':                     round(bwt, 3),
        'forgetting':              {k: round(v, 3) for k, v in forgetting_per_task.items()},
        'avg_forgetting':          round(avg_forgetting, 3),
        'plasticity_per_task':     plasticity_per_task,
        'training_time_per_task':  task_times,
        'inference_ms_b1':         infer_profile['ms_b1'],
        'inference_ms_b32':        infer_profile['ms_b32'],
        'adapter_params_per_task': adapter_per_task,
        'adapter_total_params':    adapter_total,
        'adapter_mb':              adapter_mb,
        'n_adapters':              len(task_adapter_sets),
        'backbone_params':         backbone_params,
        'num_classes':             le.num_classes,
        'task_names':              task_names,
        'task_class_ids':          le.task_class_ids,
        'R_matrix':                [[R[i][j] for j in range(T_done)] for i in range(T_done)],
    }
