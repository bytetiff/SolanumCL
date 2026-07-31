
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
# Reuse helpers from FeCAM
from src.trainers.fecam_leafnet_trainer import (
    _load_backbone, _extract_features,
)

TOMATO_PREFIX    = ['Tomato__']
N_STAGE1_CLASSES = 11
FEAT_DIM         = 768


# AdaGauss classifier

class AdaGaussClassifier:

    def __init__(
        self,
        feat_dim:     int   = FEAT_DIM,
        alpha_ac:     float = 0.5,
        eps:          float = 1e-6,
    ):
        self.D        = feat_dim
        self.alpha_ac = alpha_ac
        self.eps      = eps
        self.prototypes:   Dict[int, torch.Tensor] = {}
        self.cov_inverses: Dict[int, torch.Tensor] = {}

    def _anti_collapse(self, cov: torch.Tensor) -> torch.Tensor:
        trace_mean = cov.trace() / cov.shape[0]
        reg = self.alpha_ac * trace_mean * torch.eye(self.D, dtype=cov.dtype)
        return cov + reg

    def fit_class(self, class_id: int, features: torch.Tensor) -> None:
        """features: (N, D) float32 CPU."""
        feats = features.float()
        if feats.shape[0] < 2:
            raise ValueError(f'AdaGauss needs >=2 samples, got {feats.shape[0]} for class {class_id}')
        mu  = feats.mean(0)
        cov = torch.cov(feats.T)           # (D, D)
        cov = self._anti_collapse(cov)     # anti-collapse regularization
        cov = cov + self.eps * torch.eye(self.D)  # numerical stability for inv
        cov_inv = torch.linalg.inv(cov)
        self.prototypes[class_id]   = mu
        self.cov_inverses[class_id] = cov_inv

    @torch.no_grad()
    def predict(self, features: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
        if not self.prototypes:
            raise RuntimeError('AdaGaussClassifier has no fitted classes')
        feats     = features.float().cpu()
        class_ids = sorted(self.prototypes.keys())
        protos    = torch.stack([self.prototypes[c]   for c in class_ids])   # (C, D)
        Sigmas    = torch.stack([self.cov_inverses[c] for c in class_ids])   # (C, D, D)

        N     = feats.shape[0]
        preds = torch.empty(N, dtype=torch.long)
        cids  = torch.tensor(class_ids, dtype=torch.long)

        for i in range(0, N, chunk_size):
            chunk = feats[i:i + chunk_size]                      # (B, D)
            diff  = chunk.unsqueeze(1) - protos.unsqueeze(0)     # (B, C, D)
            tmp   = torch.einsum('bci,cij->bcj', diff, Sigmas)   # (B, C, D)
            dist  = (tmp * diff).sum(-1)                          # (B, C)
            idx   = dist.argmin(dim=1)
            preds[i:i + chunk.shape[0]] = cids[idx]
        return preds


# Evaluation

@torch.no_grad()
def _evaluate_adagauss(
    classifier: AdaGaussClassifier,
    model:      TomatoConvNeXt,
    samples:    List[Tuple[str, int]],
    device:     str,
    batch_size: int = 64,
) -> float:
    if not samples:
        return 0.0
    feats, labels = _extract_features(model, samples, device, batch_size)
    preds = classifier.predict(feats)
    return 100.0 * (preds == labels).sum().item() / len(labels)


# Main runner

def run_adagauss_leafnet(
    run_id:        int   = 1,
    seed:          int   = 42,
    batch_size:    int   = 64,
    device:        str   = 'xpu',
    imagenet_only: bool  = True,
    alpha_ac:      float = 0.5,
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
    classifier = AdaGaussClassifier(feat_dim=FEAT_DIM, alpha_ac=alpha_ac)

    all_task_names: List[str] = ['Tomato']
    all_test_data:  Dict[int, List] = {0: tomato_test}

    T = 1 + len(LEAFNET_TASKS)
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]

    print(f'\n[Run {run_id}] Task 1/{T}: Tomato  (n_classes={len(tomato_cls)})')
    tom_feats, tom_labels = _extract_features(model, tomato_train, device, batch_size)
    for class_id in le.task_class_ids[0]:
        mask = (tom_labels == class_id)
        if mask.sum() < 2:
            continue
        classifier.fit_class(class_id, tom_feats[mask])
    del tom_feats, tom_labels

    r00 = _evaluate_adagauss(classifier, model, tomato_test, device, batch_size)
    R[0][0] = round(r00, 3)
    print(f'  R[0][0] (Tomato): {r00:.2f}%')

    task_times: Dict[str, float] = {}
    plasticity: Dict[str, float] = {}

    for task_idx, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        t_task = time.time()
        j      = task_idx + 1

        raw         = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_cls    = sorted({c for _, c in raw})
        le.fit_new(task_cls)
        labeled     = _assign_labels(raw, le)
        tr, _, te   = _stratified_split(labeled, seed=seed)

        all_task_names.append(task_name)
        all_test_data[j] = te

        print(f'\n[Run {run_id}] Task {j+1}/{T}: {task_name}  '
              f'(train={len(tr)}, test={len(te)})')

        feats, lbls = _extract_features(model, tr, device, batch_size)
        for class_id in le.task_class_ids[j]:
            mask = (lbls == class_id)
            if mask.sum() < 2:
                print(f'  [WARN] class {class_id}: {mask.sum()} samples — skip')
                continue
            classifier.fit_class(class_id, feats[mask])
        del feats, lbls

        acc_now = _evaluate_adagauss(classifier, model, te, device, batch_size)
        plasticity[task_name] = round(acc_now, 3)
        R[j][j] = round(acc_now, 3)

        for i in range(j):
            t_name = all_task_names[i]
            acc_i  = _evaluate_adagauss(classifier, model, all_test_data[i], device, batch_size)
            R[i][j] = round(acc_i, 3)
            print(f'  R[{i}][{j}] ({t_name}): {acc_i:.2f}%')

        task_times[task_name] = round(time.time() - t_task, 1)

    T_done  = len(all_task_names)
    accuracy: Dict[str, float] = {
        name: round(R[i][T_done - 1], 3)
        for i, name in enumerate(all_task_names)
    }
    avg_acc = sum(accuracy.values()) / len(accuracy)

    bwt_vals = [
        R[i][T_done - 1] - R[i][i]
        for i in range(T_done - 1)
        if R[i][T_done - 1] is not None and R[i][i] is not None
    ]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    forgetting: Dict[str, float] = {}
    for i in range(T_done - 1):
        name  = all_task_names[i]
        peak  = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done - 1]
        forgetting[name] = round(max(0.0, peak - final), 3)
    avg_forgetting = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0

    n_classes   = len(classifier.prototypes)
    memory_mb   = round(n_classes * FEAT_DIM * FEAT_DIM * 4 / 1e6, 1)  # cov_inv only
    elapsed     = time.time() - t_start

    print(f'\n[Run {run_id}] Done in {elapsed/60:.1f} min')
    print(f'  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  Forgetting={avg_forgetting:.2f}%')
    print(f'  Classifier memory: {memory_mb} MB  (alpha_ac={alpha_ac})')

    return {
        'method':              'adagauss_leafnet',
        'run_id':              run_id,
        'seed':                seed,
        'imagenet_only':       imagenet_only,
        'alpha_ac':            alpha_ac,
        'device':              device,
        'elapsed_s':           round(elapsed, 1),
        'accuracy':            accuracy,
        'avg_acc':             round(avg_acc, 5),
        'bwt':                 round(bwt, 3),
        'forgetting':          forgetting,
        'avg_forgetting':      round(avg_forgetting, 3),
        'plasticity_per_task': plasticity,
        'training_time_per_task': task_times,
        'num_classes':         n_classes,
        'classifier_mb':       memory_mb,
        'task_names':          all_task_names,
        'R_matrix':            R,
    }
