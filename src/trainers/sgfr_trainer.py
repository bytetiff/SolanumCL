
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

try:
    import intel_extension_for_pytorch as ipex
    _HAS_IPEX = True
except ImportError:
    _HAS_IPEX = False

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.models.convnext_model import (
    TomatoConvNeXt, expand_classifier_head,
)
from src.models.sgfr_buffer import SGFRBuffer, load_k_star_map, compute_budgets_proportional
from src.evaluators.buffer_coverage import compute_buffer_coverage

RAW     = ROOT / 'src' / 'data' / 'raw'
PV_ROOT = RAW / 'plantvillage'
PD_ROOT = RAW / 'plantdoc'
TV_ROOT = RAW / 'Tomato-Village'
CKPT_S1  = ROOT / 'checkpoints' / 'stage1' / 'stage1_plantvillage_best.pth'
ANISO    = ROOT / 'reports' / 'anisotropy' / 'summary_table.txt'
CKPT_CIL = ROOT / 'checkpoints' / 'cil'

DTYPE = torch.bfloat16
_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)

TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.1, 0.05),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])
TEST_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(_MEAN, _STD),
])

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}


class _FlatDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label


def _scan_dir(root: Path) -> List[Tuple[str, str]]:
    samples: Dict[str, Tuple[str, str]] = {}
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        for img_path in cls_dir.rglob('*'):
            if img_path.suffix in _IMG_EXTS:
                key = str(img_path).lower()
                if key not in samples:
                    samples[key] = (str(img_path), cls_dir.name)
    return list(samples.values())


def _assign_labels(
    samples: List[Tuple[str, str]],
    le: IncrementalLabelEncoder,
) -> List[Tuple[str, int]]:
    return [(path, le.transform(cls)) for path, cls in samples]


def _collect_task_data(
    le: IncrementalLabelEncoder,
    seed: int = 42,
) -> Tuple[List, List, List, List, List, List]:
    import random as _rnd

    pv_raw     = _scan_dir(PV_ROOT)
    pv_classes = sorted({cls for _, cls in pv_raw})
    le.fit_new(pv_classes)
    pv_labeled = _assign_labels(pv_raw, le)

    rng = _rnd.Random(seed)
    shuffled = pv_labeled[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    pv_train = shuffled[:int(0.70 * n)]
    pv_test  = shuffled[int(0.70 * n) + int(0.15 * n):]

    pd_raw_train = _scan_dir(PD_ROOT / 'train')
    pd_raw_test  = _scan_dir(PD_ROOT / 'test')
    pd_classes   = sorted({cls for _, cls in pd_raw_train + pd_raw_test})
    le.fit_new(pd_classes)
    pd_train = _assign_labels(pd_raw_train, le)
    pd_test  = _assign_labels(pd_raw_test,  le)

    tv_raw_train = _scan_dir(TV_ROOT / 'train')
    tv_raw_test  = _scan_dir(TV_ROOT / 'val')
    tv_classes   = sorted({cls for _, cls in tv_raw_train + tv_raw_test})
    le.fit_new(tv_classes)
    tv_train = _assign_labels(tv_raw_train, le)
    tv_test  = _assign_labels(tv_raw_test,  le)

    print(f'[PV] {len(pv_labeled)} images,  {len(pv_classes)} classes')
    print(f'[PD] {len(pd_train)} train, {len(pd_test)} test, '
          f'{len(pd_classes)} classes')
    print(f'[TV] {len(tv_train)} train, {len(tv_test)} test, '
          f'{len(tv_classes)} classes')
    return pv_train, pv_test, pd_train, pd_test, tv_train, tv_test


def _load_base_model(device: str, cosine_head: bool = False) -> TomatoConvNeXt:
    model = TomatoConvNeXt(num_classes=10, pretrained=False, cosine_head=cosine_head)
    ckpt  = torch.load(str(CKPT_S1), map_location='cpu')
    state = ckpt.get('model_state_dict', ckpt)

    model_state = model.state_dict()
    filtered = {k: v for k, v in state.items()
                if k in model_state and v.shape == model_state[k].shape}
    model.load_state_dict(filtered, strict=False)
    model = model.to(device)

    model.model.convnext.requires_grad_(False)
    print(f'[OK] Stage-1 backbone loaded + frozen '
          f'({len(filtered)} tensors matched)')
    return model


@torch.no_grad()
def extract_features(
    model:      TomatoConvNeXt,
    samples:    List[Tuple[str, int]],
    device:     str,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    feat_list: List[torch.Tensor] = []

    def _hook(module: nn.Module, inp, out):
        feat_list.append(inp[0].detach().float().cpu())

    handle = model.model.classifier.register_forward_hook(_hook)

    loader = DataLoader(
        _FlatDataset(samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    labels_list: List[int] = []

    for imgs, labels in loader:
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            _ = model(imgs.to(device))
        labels_list.extend(labels.tolist())

    handle.remove()
    return (torch.cat(feat_list, dim=0),
            torch.tensor(labels_list, dtype=torch.long))


@torch.no_grad()
def evaluate_cil(
    model:        TomatoConvNeXt,
    test_samples: List[Tuple[str, int]],
    device:       str,
    batch_size:   int = 64,
) -> float:
    loader = DataLoader(
        _FlatDataset(test_samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            logits = model(imgs)
        preds    = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += len(labels)
    return 100.0 * correct / total if total > 0 else 0.0


@torch.no_grad()
def evaluate_ncm(
    model:      TomatoConvNeXt,
    samples:    List[Tuple[str, int]],
    prototypes: Dict[int, torch.Tensor],
    device:     str,
    batch_size: int = 32,
) -> float:
    class_ids    = sorted(prototypes.keys())
    proto_matrix = torch.stack(
        [prototypes[c] for c in class_ids]
    ).float().to(device)                           # [C, 768]

    feat_list:  List[torch.Tensor] = []
    label_list: List[int]          = []

    def _hook(module: nn.Module, inp, out):
        feat_list.append(inp[0].detach().float().cpu())

    handle = model.model.classifier.register_forward_hook(_hook)
    loader = DataLoader(
        _FlatDataset(samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    for imgs, labels in loader:
        with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
            _ = model(imgs.to(device))
        label_list.extend(labels.tolist())

    handle.remove()

    features    = torch.cat(feat_list, dim=0).to(device)  # [N, 768]
    true_labels = torch.tensor(label_list)

    dists      = torch.cdist(features.float(), proto_matrix)  # [N, C]
    pred_local = dists.argmin(dim=1).cpu()
    preds      = torch.tensor([class_ids[i] for i in pred_local.tolist()])

    correct = (preds == true_labels).sum().item()
    return 100.0 * correct / len(true_labels) if len(true_labels) > 0 else 0.0


def masked_ce_loss(
    logits:        torch.Tensor,
    labels:        torch.Tensor,
    task_class_ids: List[int],
) -> torch.Tensor:
    mask   = torch.zeros(logits.size(1), dtype=torch.bool, device=logits.device)
    mask[task_class_ids] = True
    masked = logits.masked_fill(~mask.unsqueeze(0), float('-inf'))
    return F.cross_entropy(masked, labels)


def _train_task_with_replay(
    model:          TomatoConvNeXt,
    task_feats:     torch.Tensor,    # [N, 768] float32 CPU
    task_labels:    torch.Tensor,    # [N] long  CPU
    task_class_ids: List[int],
    buffer:         SGFRBuffer,
    n_epochs:       int,
    batch_size:     int,
    lr:             float,
    replay_ratio:   float,
    lambda_replay:  float,
    device:         str,
) -> None:
    if n_epochs == 0:
        return

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=1e-6
    )

    n        = task_feats.shape[0]
    replay_n = max(1, int(batch_size * replay_ratio))

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm       = torch.randperm(n)
        total_loss = 0.0
        n_batches  = 0

        for start in range(0, n, batch_size):
            idx    = perm[start : start + batch_size]
            feats  = task_feats[idx].to(device)
            labels = task_labels[idx].to(device)

            optimizer.zero_grad()

            with torch.amp.autocast('xpu', enabled=(device == 'xpu'), dtype=DTYPE):
                logits    = model.model.classifier(feats)
                loss_new  = masked_ce_loss(logits, labels, task_class_ids)

            replay = buffer.get_replay_batch(replay_n)
            if replay is not None:
                r_feats, r_labels = replay
                r_feats  = r_feats.to(device)
                r_labels = r_labels.to(device)
                with torch.amp.autocast('xpu', enabled=(device == 'xpu'),
                                        dtype=DTYPE):
                    r_logits   = model.model.classifier(r_feats)
                    loss_replay = F.cross_entropy(r_logits, r_labels)
                loss = loss_new + lambda_replay * loss_replay
            else:
                loss = loss_new

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        if epoch % 5 == 0 or epoch == n_epochs:
            print(f'  Epoch {epoch:3d}/{n_epochs}  loss={avg_loss:.4f}')


def run_sgfr(
    run_id:          int,
    seed:            int,
    strategy:        str   = 'sgfr',
    budget:          int   = 50,
    epochs_per_task: List[int] = None,
    batch_size:      int   = 64,
    lr:              float = 3e-4,
    replay_ratio:    float = 0.3,
    lambda_replay:   float = 2.0,
    device:          str   = 'xpu',
    cosine_head:     bool  = False,
    psize:           bool  = True,
) -> dict:
    if epochs_per_task is None:
        epochs_per_task = [10, 30, 10]

    torch.manual_seed(seed)
    t0_run = time.time()

    k_star_by_dataset = load_k_star_map(ANISO)
    print(f'[SGFR] k_star: {k_star_by_dataset}')

    import random as _rnd

    le  = IncrementalLabelEncoder(normalize=True)
    rng = _rnd.Random(seed)

    model = _load_base_model(device, cosine_head=cosine_head)

    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _tmp_opt = torch.optim.AdamW(model.parameters(), lr=lr)
        model, _ = ipex.optimize(model, optimizer=_tmp_opt, dtype=DTYPE)
        del _tmp_opt
        model.model.convnext.requires_grad_(False)
        print('[OK] IPEX optimize applied (full model, backbone re-frozen)')

    buffer = SGFRBuffer(budget_per_class=budget, strategy=strategy)
    all_class_features: Dict[int, torch.Tensor] = {}

    task_names       = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
    task_test_cache: Dict[int, List] = {}
    R = [[None] * 3 for _ in range(3)]

    for t, task_name in enumerate(task_names):
        n_epochs = epochs_per_task[t]
        k_star   = k_star_by_dataset[task_name]

        if task_name == 'PlantVillage':
            raw      = _scan_dir(PV_ROOT)
            classes  = sorted({cls for _, cls in raw})
            le.fit_new(classes)
            labeled  = _assign_labels(raw, le)
            shuffled = labeled[:]
            rng.shuffle(shuffled)
            n         = len(shuffled)
            train_raw = shuffled[:int(0.70 * n)]
            test_raw  = shuffled[int(0.85 * n):]
        elif task_name == 'PlantDoc':
            raw_tr   = _scan_dir(PD_ROOT / 'train')
            raw_te   = _scan_dir(PD_ROOT / 'test')
            classes  = sorted({cls for _, cls in raw_tr + raw_te})
            le.fit_new(classes)
            train_raw = _assign_labels(raw_tr, le)
            test_raw  = _assign_labels(raw_te, le)
        else:  # TomatoVillage
            raw_tr   = _scan_dir(TV_ROOT / 'train')
            raw_te   = _scan_dir(TV_ROOT / 'val')
            classes  = sorted({cls for _, cls in raw_tr + raw_te})
            le.fit_new(classes)
            train_raw = _assign_labels(raw_tr, le)
            test_raw  = _assign_labels(raw_te, le)

        task_class_ids     = le.get_task_classes(t)
        n_new              = le.n_new_for_last_task()
        task_test_cache[t] = test_raw

        print(f'\n[Run {run_id}] Task {t}: {task_name} arrived  '
              f'(n_new={n_new}, total_classes={le.num_classes}, '
              f'k_star={k_star}, strategy={strategy})')
        print(f'  train={len(train_raw)}, test={len(test_raw)}, '
              f'task_ids={task_class_ids}')

        if n_new > 0 and t > 0:
            expand_classifier_head(model, n_new)
            model.model.convnext.requires_grad_(False)

        print(f'  Extracting features...')
        task_feats, task_labels = extract_features(
            model, train_raw, device, batch_size=batch_size
        )
        print(f'  Features: {task_feats.shape}')

        class_to_feats:  Dict[int, List[torch.Tensor]] = defaultdict(list)
        class_to_labels: Dict[int, List[int]]           = defaultdict(list)
        for feat, lbl in zip(task_feats, task_labels.tolist()):
            class_to_feats[lbl].append(feat)
            class_to_labels[lbl].append(lbl)

        for class_id, feats in class_to_feats.items():
            all_class_features[class_id] = torch.stack(feats)

        prev_seen  = set(
            idx for k in range(t) for idx in le.task_class_ids[k]
        )

        class_sizes = {cid: len(feats) for cid, feats in class_to_feats.items()}
        if psize:
            task_k_star = {cid: k_star for cid in class_sizes}
            class_budgets = compute_budgets_proportional(
                class_sizes,
                B_total=buffer.budget_per_class * len(class_sizes),
                k_star_map=task_k_star,
            )
        else:
            class_budgets = {cid: buffer.budget_per_class for cid in class_sizes}

        for class_id in task_class_ids:
            if class_id not in class_to_feats:
                continue
            feats_t  = torch.stack(class_to_feats[class_id])
            labels_t = torch.tensor(class_to_labels[class_id], dtype=torch.long)
            merge    = class_id in prev_seen
            buffer.build_and_store(class_id, feats_t, labels_t, k_star,
                                   merge=merge,
                                   budget=class_budgets[class_id])

        print(f'  Buffer: {buffer}')

        _train_task_with_replay(
            model=model,
            task_feats=task_feats,
            task_labels=task_labels,
            task_class_ids=task_class_ids,
            buffer=buffer,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            replay_ratio=replay_ratio,
            lambda_replay=lambda_replay,
            device=device,
        )

        for i in range(t + 1):
            acc = evaluate_cil(model, task_test_cache[i], device)
            R[i][t] = round(acc, 3)
            print(f'  R[{i}][{t}] ({task_names[i]}): {acc:.2f}%')

        ckpt_dir = CKPT_CIL / f'sgfr_v2' / f'run_{run_id:02d}'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'task':             t,
            'task_name':        task_name,
            'run_id':           run_id,
            'seed':             seed,
            'num_classes':      le.num_classes,
            'task_class_ids':   le.task_class_ids,
            'strategy':         strategy,
            'budget':           budget,
        }, ckpt_dir / f'task{t}_{task_name.lower()}.pth')
        print(f'  [ckpt] Saved task {t} checkpoint')

    final_accs = {task_names[i]: R[i][2] for i in range(3)}
    avg_acc    = sum(final_accs.values()) / 3
    bwt        = sum(R[i][2] - R[i][i] for i in range(2)) / 2
    forgetting = {task_names[i]: round(R[i][i] - R[i][2], 3) for i in range(2)}
    avg_f      = sum(forgetting.values()) / 2

    ckpt_dir = CKPT_CIL / f'sgfr_v2' / f'run_{run_id:02d}'
    torch.save(buffer.buffer, ckpt_dir / 'buffer_final.pt')
    print(f'  [ckpt] Saved final buffer → {ckpt_dir / "buffer_final.pt"}')

    cov_result = compute_buffer_coverage(buffer, all_class_features)
    mean_cov   = round(cov_result['mean'] * 100, 2)

    elapsed = time.time() - t0_run
    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  PV={final_accs["PlantVillage"]:.2f}%  '
          f'PD={final_accs["PlantDoc"]:.2f}%  '
          f'TV={final_accs["TomatoVillage"]:.2f}%  '
          f'BWT={bwt:.2f}%  Coverage={mean_cov:.1f}%')

    budget_mode = 'psize' if psize else 'uniform'
    return {
        'run_id':          run_id,
        'seed':            seed,
        'method':          f'sgfr_{strategy}{"_cosine" if cosine_head else ""}_{budget_mode}',
        'strategy':        strategy,
        'budget':          budget,
        'budget_mode':     budget_mode,
        'device':          device,
        'elapsed_s':       round(elapsed, 1),
        'accuracy':        final_accs,
        'avg_acc':         round(avg_acc, 5),
        'bwt':             round(bwt, 3),
        'forgetting':      forgetting,
        'avg_forgetting':  round(avg_f, 5),
        'buffer_coverage': mean_cov,
        'R_matrix':        [[R[i][j] for j in range(3)] for i in range(3)],
        'num_classes':     le.num_classes,
        'task_class_ids':  le.task_class_ids,
    }
