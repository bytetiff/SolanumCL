
from __future__ import annotations

import sys
import time
import random as _rnd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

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
    DTYPE, TEST_TF,
    _FlatDataset, _scan_leafnet_prefix, _assign_labels, _stratified_split,
)

TOMATO_PREFIX    = ['Tomato__']
N_STAGE1_CLASSES = 11
FEAT_DIM         = 768   # ConvNeXt-Tiny pooler_output


# Backbone

def _load_backbone(device: str, imagenet_only: bool = False) -> TomatoConvNeXt:
    if imagenet_only:
        model = TomatoConvNeXt(num_classes=N_STAGE1_CLASSES, pretrained=True)
        print('[ImageNet] Loaded pretrained ConvNeXt-Tiny (no Stage-1)')
    else:
        model = TomatoConvNeXt(num_classes=N_STAGE1_CLASSES, pretrained=False)
        ckpt_candidates = sorted(CKPT_S1.glob('best_*.pth')) if CKPT_S1.exists() else []
        if ckpt_candidates:
            ckpt  = torch.load(str(ckpt_candidates[-1]), map_location='cpu', weights_only=False)
            state = ckpt.get('model_state_dict', ckpt)
            ms    = model.state_dict()
            model.load_state_dict(
                {k: v for k, v in state.items() if k in ms and v.shape == ms[k].shape},
                strict=False,
            )
            print(f'[Stage-1] Loaded checkpoint: {ckpt_candidates[-1].name}')
    model = model.to(device)
    if _HAS_IPEX and device == 'xpu':
        model.model.convnext.requires_grad_(True)
        _opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model, _ = ipex.optimize(model, optimizer=_opt, dtype=DTYPE)
        del _opt
    model.model.convnext.requires_grad_(False)
    model.eval()
    return model


# FeCAM classifier

class FeCAMClassifier:

    def __init__(
        self,
        feat_dim:      int   = FEAT_DIM,
        lambda_tukey:  float = 0.5,
        gamma1:        float = 1.0,
        gamma2:        float = 1.0,
    ):
        self.D            = feat_dim
        self.lambda_tukey = lambda_tukey
        self.gamma1       = gamma1
        self.gamma2       = gamma2
        self.prototypes:   Dict[int, torch.Tensor] = {}
        self.cov_inverses: Dict[int, torch.Tensor] = {}

    def _tukey(self, x: torch.Tensor) -> torch.Tensor:
        if self.lambda_tukey == 1.0:
            return x
        return torch.abs(x).pow(self.lambda_tukey)

    def _shrink(self, cov: torch.Tensor) -> torch.Tensor:
        # Eq. (8): Sigma_s = Sigma + gamma1 * V1 * I + gamma2 * V2 * (1 - I)
        D = cov.shape[0]
        eye = torch.eye(D, device=cov.device, dtype=cov.dtype)
        diag_mask = eye.bool()
        V1 = cov[diag_mask].mean()
        V2 = cov[~diag_mask].mean()
        return cov + self.gamma1 * V1 * eye + self.gamma2 * V2 * (1.0 - eye)

    @staticmethod
    def _correlation_normalize(cov: torch.Tensor) -> torch.Tensor:
        # Eq. (7): Sigma_hat(i,j) = Sigma(i,j) / (sigma(i) * sigma(j))
        std = torch.sqrt(torch.diag(cov))
        return cov / (std.unsqueeze(0) * std.unsqueeze(1))

    def fit_class(self, class_id: int, features: torch.Tensor) -> None:
        feats = self._tukey(features.float().cpu())
        if feats.shape[0] < 2:
            raise ValueError(f'FeCAM needs >=2 samples per class, got {feats.shape[0]} for class {class_id}')
        mu      = feats.mean(0)
        cov     = torch.cov(feats.T)
        cov     = self._shrink(cov)                    # Eq. (8)
        cov     = self._correlation_normalize(cov)     # Eq. (7)
        cov_inv = torch.linalg.inv(cov)
        self.prototypes[class_id]   = mu
        self.cov_inverses[class_id] = cov_inv

    @torch.no_grad()
    def predict(
        self,
        features: torch.Tensor,
        chunk_size: int = 128,
        allowed_class_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        if not self.prototypes:
            raise RuntimeError('FeCAMClassifier has no fitted classes')
        feats   = self._tukey(features.float().cpu())          # (N, D)
        if allowed_class_ids is None:
            class_ids = sorted(self.prototypes.keys())
        else:
            allowed = set(int(class_id) for class_id in allowed_class_ids)
            class_ids = [class_id for class_id in sorted(self.prototypes) if class_id in allowed]
            if not class_ids:
                raise ValueError('no FeCAM classes remain after applying allowed_class_ids')
        protos  = torch.stack([self.prototypes[c]   for c in class_ids])  # (C, D)
        Sigmas  = torch.stack([self.cov_inverses[c] for c in class_ids])  # (C, D, D)

        N = feats.shape[0]
        preds = torch.empty(N, dtype=torch.long)
        cls_id_tensor = torch.tensor(class_ids, dtype=torch.long)

        for i in range(0, N, chunk_size):
            chunk = feats[i:i + chunk_size]                       # (B, D)
            diff  = chunk.unsqueeze(1) - protos.unsqueeze(0)       # (B, C, D)
            tmp   = torch.einsum('bci,cij->bcj', diff, Sigmas)     # (B, C, D)
            dist  = (tmp * diff).sum(-1)                           # (B, C)
            idx   = dist.argmin(dim=1)                              # (B,)
            preds[i:i + chunk.shape[0]] = cls_id_tensor[idx]
        return preds


# Feature extraction

@torch.no_grad()
def _extract_features(
    model:       TomatoConvNeXt,
    samples:     List[Tuple[str, int]],
    device:      str,
    batch_size:  int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not samples:
        return torch.empty(0, FEAT_DIM), torch.empty(0, dtype=torch.long)
    loader = DataLoader(
        _FlatDataset(samples, TEST_TF),
        batch_size=batch_size, shuffle=False, num_workers=0,
    )
    model.eval()
    feats_list:  List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        if device == 'xpu':
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                out = model.model.convnext(pixel_values=imgs)
        else:
            out = model.model.convnext(pixel_values=imgs)
        feats_list.append(out.pooler_output.float().cpu())
        labels_list.append(labels.cpu())
    return torch.cat(feats_list), torch.cat(labels_list)


@torch.no_grad()
def _evaluate_fecam(
    classifier: FeCAMClassifier,
    model:      TomatoConvNeXt,
    samples:    List[Tuple[str, int]],
    device:     str,
    batch_size: int = 64,
    allowed_class_ids: Optional[List[int]] = None,
) -> float:
    if not samples:
        return 0.0
    feats, labels = _extract_features(model, samples, device, batch_size)
    preds = classifier.predict(feats, allowed_class_ids=allowed_class_ids)
    return 100.0 * (preds == labels).sum().item() / len(labels)


def make_fecam_leafnet_protocol(
    *,
    batch_size: int,
    device: str,
    imagenet_only: bool,
    lambda_tukey: float = 0.5,
    gamma1: float = 1.0,
    gamma2: float = 1.0,
) -> dict:
    task_names: List[str] = []
    task_class_ids: List[List[int]] = []
    task_class_names: List[List[str]] = []
    next_class_id = 0

    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_cls = sorted({c for _, c in tomato_raw})
    task_names.append('Tomato')
    tomato_ids = list(range(next_class_id, next_class_id + len(tomato_cls)))
    next_class_id += len(tomato_cls)
    task_class_ids.append(tomato_ids)
    task_class_names.append(tomato_cls)

    for task_name, prefixes in LEAFNET_TASKS:
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_cls = sorted({c for _, c in raw})
        task_names.append(task_name)
        class_ids = list(range(next_class_id, next_class_id + len(task_cls)))
        next_class_id += len(task_cls)
        task_class_ids.append(class_ids)
        task_class_names.append(task_cls)

    return {
        'method': 'fecam_leafnet',
        'dataset': 'leafnet',
        'dataset_root': str(LEAFNET_ROOT),
        'task_order': 'tomato_then_leafnet_tasks',
        'n_tasks': len(task_names),
        'class_count_total': next_class_id,
        'task_names': task_names,
        'task_class_ids': task_class_ids,
        'task_raw_class_ids': task_class_ids,
        'task_class_names': task_class_names,
        'label_mode': 'dense_incremental_by_task_order',
        'backbone': 'convnext_tiny',
        'pretraining': 'imagenet1k' if imagenet_only else 'tomato_stage1',
        'feature_dim': FEAT_DIM,
        'feature_extractor': 'frozen',
        'classifier': 'fecam_mahalanobis_ncm',
        'lambda_tukey': lambda_tukey,
        'gamma1': gamma1,
        'gamma2': gamma2,
        'batch_size': batch_size,
        'device': device,
        'calibrate_diagonal': False,
        'calibration_status': 'not_applicable_non_linear_mahalanobis_ncm',
    }


def run_fecam_leafnet(
    run_id:        int   = 1,
    seed:          int   = 42,
    batch_size:    int   = 64,
    device:        str   = 'xpu',
    imagenet_only: bool  = True,
    lambda_tukey:  float = 0.5,
    gamma1:        float = 1.0,
    gamma2:        float = 1.0,
    save_dir:      Optional[Path] = None,
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)

    if save_dir:
        save_dir = Path(save_dir) / f'run_{run_id:02d}'
        save_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    le      = IncrementalLabelEncoder(normalize=False)

    tomato_raw  = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_cls  = sorted({c for _, c in tomato_raw})
    le.fit_new(tomato_cls)
    tomato_data = _assign_labels(tomato_raw, le)
    tomato_train, _, tomato_test = _stratified_split(tomato_data, seed=seed)

    model      = _load_backbone(device, imagenet_only=imagenet_only)
    classifier = FeCAMClassifier(
        feat_dim=FEAT_DIM, lambda_tukey=lambda_tukey,
        gamma1=gamma1, gamma2=gamma2,
    )

    all_task_names: List[str] = ['Tomato']
    all_test_data:  Dict[int, List] = {0: tomato_test}
    task_class_ids_seen: List[List[int]] = [[int(class_id) for class_id in le.task_class_ids[0]]]
    task_class_names: List[List[str]] = [tomato_cls]
    task_train_counts: Dict[str, int] = {'Tomato': len(tomato_train)}
    task_test_counts: Dict[str, int] = {'Tomato': len(tomato_test)}
    masked_diagonal: Dict[str, float] = {}
    diagonal_gap: Dict[str, float] = {}

    T = 1 + len(LEAFNET_TASKS)
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]

    print(f'\n[Run {run_id}] Task 1/{T}: Tomato  (n_classes={len(tomato_cls)})')
    print(f'  fitting {len(tomato_train)} train samples → per-class mu+cov')

    tom_feats, tom_labels = _extract_features(model, tomato_train, device, batch_size)
    for class_id in le.task_class_ids[0]:
        mask = (tom_labels == class_id)
        if mask.sum().item() == 0:
            continue
        classifier.fit_class(class_id, tom_feats[mask])
    del tom_feats, tom_labels

    r00 = _evaluate_fecam(classifier, model, tomato_test, device, batch_size)
    R[0][0] = round(r00, 3)
    masked00 = _evaluate_fecam(
        classifier,
        model,
        tomato_test,
        device,
        batch_size,
        allowed_class_ids=task_class_ids_seen[0],
    )
    masked_diagonal['Tomato'] = round(masked00, 3)
    diagonal_gap['Tomato'] = round(masked00 - r00, 3)
    print(f'  R[0][0] (Tomato): {r00:.2f}%  masked={masked00:.2f}%  gap={masked00-r00:.2f} pp')

    task_times: Dict[str, float] = {}
    plasticity: Dict[str, float] = {}

    for task_idx, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        t_task = time.time()
        j      = task_idx + 1   # column in R

        raw         = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_cls    = sorted({c for _, c in raw})
        new_ids     = le.fit_new(task_cls)
        labeled     = _assign_labels(raw, le)
        tr, _, te   = _stratified_split(labeled, seed=seed)

        all_task_names.append(task_name)
        all_test_data[j] = te
        current_class_ids = [int(class_id) for class_id in le.task_class_ids[j]]
        task_class_ids_seen.append(current_class_ids)
        task_class_names.append(task_cls)
        task_train_counts[task_name] = len(tr)
        task_test_counts[task_name] = len(te)

        n_new   = len(new_ids)
        n_total = le.num_classes

        print(f'\n[Run {run_id}] Task {j+1}/{T}: {task_name}  '
              f'(n_new={n_new}, total={n_total})')
        print(f'  train={len(tr)}, test={len(te)}')

        # Fit per-class statistics for this task
        feats, lbls = _extract_features(model, tr, device, batch_size)
        for class_id in le.task_class_ids[j]:
            mask = (lbls == class_id)
            if mask.sum().item() < 2:
                print(f'  [WARN] class {class_id} has only {mask.sum().item()} samples — skip')
                continue
            classifier.fit_class(class_id, feats[mask])
        del feats, lbls

        # Plasticity: accuracy on current task right after fitting
        acc_now = _evaluate_fecam(classifier, model, te, device, batch_size)
        plasticity[task_name] = round(acc_now, 3)
        R[j][j] = round(acc_now, 3)
        masked_now = _evaluate_fecam(
            classifier,
            model,
            te,
            device,
            batch_size,
            allowed_class_ids=current_class_ids,
        )
        masked_diagonal[task_name] = round(masked_now, 3)
        diagonal_gap[task_name] = round(masked_now - acc_now, 3)
        print(f'  R[{j}][{j}] ({task_name}): {acc_now:.2f}%  masked={masked_now:.2f}%  gap={masked_now-acc_now:.2f} pp')

        # Re-evaluate ALL previous tasks
        for i in range(j):
            t_name = all_task_names[i]
            acc_i  = _evaluate_fecam(
                classifier, model, all_test_data[i], device, batch_size
            )
            R[i][j] = round(acc_i, 3)
            print(f'  R[{i}][{j}] ({t_name}): {acc_i:.2f}%')

        task_times[task_name] = round(time.time() - t_task, 1)

    T_done = len(all_task_names)

    accuracy: Dict[str, float] = {}
    for i, name in enumerate(all_task_names):
        accuracy[name] = round(R[i][T_done - 1], 3)

    avg_acc = sum(accuracy.values()) / len(accuracy)

    bwt_vals = [R[i][T_done - 1] - R[i][i]
                for i in range(T_done - 1)
                if R[i][T_done - 1] is not None and R[i][i] is not None]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    forgetting: Dict[str, float] = {}
    for i in range(T_done - 1):
        name  = all_task_names[i]
        peak  = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done - 1]
        forgetting[name] = round(max(0.0, peak - final), 3)
    avg_forgetting = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0
    gap_vals = list(diagonal_gap.values())
    mean_gap = sum(gap_vals) / len(gap_vals) if gap_vals else 0.0

    elapsed = time.time() - t_start
    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  Forgetting={avg_forgetting:.2f}%  gap={mean_gap:.2f} pp')

    n_classes = len(classifier.prototypes)
    proto_bytes  = n_classes * FEAT_DIM * 4
    covinv_bytes = n_classes * FEAT_DIM * FEAT_DIM * 4
    total_mb     = (proto_bytes + covinv_bytes) / 1e6

    return {
        'method':                'fecam_leafnet',
        'run_id':                run_id,
        'seed':                  seed,
        'dataset':               'leafnet',
        'dataset_root':          str(LEAFNET_ROOT),
        'backbone':              'convnext_tiny',
        'pretraining':           'imagenet1k' if imagenet_only else 'tomato_stage1',
        'feature_extractor':     'frozen',
        'classifier':            'fecam_mahalanobis_ncm',
        'n_tasks':               T_done,
        'imagenet_only':         imagenet_only,
        'lambda_tukey':          lambda_tukey,
        'gamma1':                gamma1,
        'gamma2':                gamma2,
        'device':                device,
        'elapsed_s':             round(elapsed, 1),
        'accuracy':              accuracy,
        'avg_acc':               round(avg_acc, 5),
        'bwt':                   round(bwt, 3),
        'forgetting':            forgetting,
        'avg_forgetting':        round(avg_forgetting, 3),
        'masked_diagonal':       masked_diagonal,
        'diagonal_gap':          diagonal_gap,
        'mean_diagonal_gap':     round(mean_gap, 5),
        'D':                     None,
        'BWT_cal':               None,
        'net_crossing':          None,
        'calibration_status':    'not_applicable_non_linear_mahalanobis_ncm',
        'plasticity_per_task':   plasticity,
        'training_time_per_task': task_times,
        'num_classes':           n_classes,
        'classifier_mb':         round(total_mb, 2),
        'task_names':            all_task_names,
        'task_class_ids':        task_class_ids_seen,
        'task_raw_class_ids':    task_class_ids_seen,
        'task_class_names':      task_class_names,
        'task_train_counts':     task_train_counts,
        'task_test_counts':      task_test_counts,
        'R_matrix':              R,
    }
