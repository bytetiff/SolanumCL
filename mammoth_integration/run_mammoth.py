"""
Run SOTA Continual Learning methods on the tomato disease dataset.

Supported methods: ewc, lwf, icarl

Usage (from project root):
    python mammoth_integration/run_mammoth.py --method ewc   --seed 42
    python mammoth_integration/run_mammoth.py --method lwf   --seed 42
    python mammoth_integration/run_mammoth.py --method icarl --seed 42 --buffer-size 500

Multiple runs:
    python mammoth_integration/run_mammoth.py --method ewc --runs 5
"""

# ── XPU patch FIRST ───────────────────────────────────────────────────────────
import sys
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

# 1. XPU patch before all other imports
sys.path.insert(0, _HERE)
import xpu_patch  # noqa: E402
DEVICE = xpu_patch.DEVICE
DTYPE  = xpu_patch.DTYPE

# 2. Path to Mammoth
_MAMMOTH_PATH = os.path.join(_ROOT, 'mammoth')
if not os.path.isdir(_MAMMOTH_PATH):
    print(f"[ERROR] Mammoth not found: {_MAMMOTH_PATH}")
    print("Install: git clone https://github.com/aimagelab/mammoth.git mammoth")
    sys.exit(1)

sys.path.insert(0, _ROOT)
sys.path.insert(0, _MAMMOTH_PATH)

# ── Imports ───────────────────────────────────────────────────────────────────
import argparse
import json
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from seq_tomato import SequentialTomato
from src.models.convnext_model import TomatoConvNeXt

# ── Results dir ───────────────────────────────────────────────────────────────
RESULTS_DIR = Path(_ROOT) / 'reports' / 'mammoth'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════
def build_model(n_classes: int = 15, pretrained: bool = True) -> nn.Module:
    """TomatoConvNeXt (HuggingFace ConvNeXt Tiny), n_classes outputs."""
    return TomatoConvNeXt(num_classes=n_classes, pretrained=pretrained)


def load_stage1_weights(model: nn.Module, ckpt_path: str) -> nn.Module:
    """Load Stage 1 checkpoint into TomatoConvNeXt (strict=True)."""
    if not os.path.isabs(ckpt_path):
        ckpt_path = os.path.join(_ROOT, ckpt_path)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state_dict = ckpt['model_state_dict']
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing:
        print(f"  [!] Missing keys: {missing}")
    if unexpected:
        print(f"  [!] Unexpected keys: {unexpected}")
    print(f"[OK] Stage 1 weights loaded: {ckpt_path}")
    return model


# ══════════════════════════════════════════════════════════════════════════════
# CL metrics
# ══════════════════════════════════════════════════════════════════════════════
def evaluate_task(model, loader, device, task_classes=None):
    """Accuracy on one test_loader. task_classes: list of valid global indices."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, labels, _ in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.xpu.amp.autocast(enabled=(device == 'xpu'), dtype=DTYPE) \
                    if device == 'xpu' else torch.no_grad():
                logits = model(imgs)

            if task_classes is not None:
                mask = torch.full_like(logits, float('-inf'))
                mask[:, task_classes] = logits[:, task_classes]
                preds = mask.argmax(dim=1)
            else:
                preds = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total   += labels.size(0)

    return correct / total if total > 0 else 0.0


def compute_cl_metrics(R):
    """R[i][j] = accuracy on task j after training task i. Returns BWT and Forgetting."""
    T = len(R)
    if T < 2:
        return 0.0, {}

    bwt = sum(R[T-1][j] - R[j][j] for j in range(T-1)) / (T-1)

    forgetting = {}
    for i in range(T-1):
        max_acc = max(R[k][i] for k in range(i, T))
        forgetting[i] = max_acc - R[T-1][i]

    return bwt, forgetting


# ══════════════════════════════════════════════════════════════════════════════
# CL methods
# ══════════════════════════════════════════════════════════════════════════════
def _run_ewc_builtin(model, dataset, args, device):
    """Elastic Weight Consolidation (Kirkpatrick et al., 2017)."""
    model = model.to(device)
    criterion  = nn.CrossEntropyLoss()
    ewc_lambda = args.ewc_lambda
    fisher     = {}
    optimal    = {}

    test_loaders = dataset.get_test_loaders()
    R = []
    dataset._current_task = 0
    task_names = dataset.get_task_names()

    # Optimizer in FP32 — autocast handles BF16 compute
    init_lr = get_task_hp(args, 0)[1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=1e-4)

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        print(f"\n  [EWC] Task {task_id}: {task_names[task_id]}  "
              f"(epochs={n_epochs}, lr={lr:.0e})")
        train_loader, _ = dataset.get_data_loaders()

        model.train()
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        for epoch in range(n_epochs):
            model.train()
            total_loss = correct = total = 0

            for imgs, labels, _ in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()

                if device == 'xpu':
                    with torch.xpu.amp.autocast(enabled=True, dtype=DTYPE):
                        logits = model(imgs)
                        ce_loss = criterion(logits, labels)
                else:
                    logits = model(imgs)
                    ce_loss = criterion(logits, labels)

                # EWC penalty
                ewc_loss = torch.tensor(0.0, device=device)
                for name, param in model.named_parameters():
                    if name in fisher:
                        ewc_loss += (fisher[name] * (param - optimal[name]) ** 2).sum()

                loss = ce_loss + ewc_lambda / 2 * ewc_loss
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)

            acc = correct / total if total > 0 else 0
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    epoch {epoch+1}/{n_epochs}  "
                      f"loss={total_loss/len(train_loader):.3f}  train_acc={acc:.3f}")

        # Compute Fisher information
        print(f"  [EWC] Computing Fisher for Task {task_id}...")
        model.eval()
        new_fisher = {n: torch.zeros_like(p, device=device)
                      for n, p in model.named_parameters() if p.requires_grad}

        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            if device == 'xpu':
                with torch.xpu.amp.autocast(enabled=True, dtype=DTYPE):
                    logits = model(imgs)
            else:
                logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            for name, param in model.named_parameters():
                if param.grad is not None:
                    new_fisher[name] += param.grad.detach() ** 2

        n_batches = len(train_loader)
        for name in new_fisher:
            new_fisher[name] /= n_batches
            if name in fisher:
                fisher[name] = fisher[name] + new_fisher[name]
            else:
                fisher[name] = new_fisher[name]
            optimal[name] = model.state_dict()[name].clone().detach()

        # Evaluate on all tasks
        row = []
        for t, tl in enumerate(test_loaders):
            acc_t = evaluate_task(model, tl, device,
                                  task_classes=dataset.TASK_CLASSES[t])
            row.append(acc_t)
            print(f"  [EWC] After Task {task_id}, Test Task {t} ({task_names[t]}): {acc_t:.4f}")
        R.append(row)

    return R


def _run_via_mammoth(method_name, dataset, args, device):
    raise NotImplementedError(
        f"Full Mammoth integration for {method_name} not available. "
        "Use built-in implementations."
    )


def _run_lwf_builtin(model, dataset, args, device):
    """Learning without Forgetting (Li & Hoiem, 2017)."""
    model = model.to(device)
    criterion    = nn.CrossEntropyLoss()
    kd_criterion = nn.KLDivLoss(reduction='batchmean')

    alpha       = args.lwf_alpha
    temperature = args.lwf_temperature
    old_model   = None

    test_loaders = dataset.get_test_loaders()
    R = []
    dataset._current_task = 0
    task_names = dataset.get_task_names()

    init_lr = get_task_hp(args, 0)[1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=1e-4)

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        print(f"\n  [LwF] Task {task_id}: {task_names[task_id]}  "
              f"(epochs={n_epochs}, lr={lr:.0e})")
        train_loader, _ = dataset.get_data_loaders()

        model.train()
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        if old_model is not None:
            old_model.eval()
            for p in old_model.parameters():
                p.requires_grad_(False)

        for epoch in range(n_epochs):
            model.train()
            total_loss = correct = total = 0

            for imgs, labels, _ in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()

                if device == 'xpu':
                    with torch.xpu.amp.autocast(enabled=True, dtype=DTYPE):
                        logits = model(imgs)
                        ce_loss = criterion(logits, labels)
                else:
                    logits = model(imgs)
                    ce_loss = criterion(logits, labels)

                kd_loss = torch.tensor(0.0, device=device)
                if old_model is not None and task_id > 0:
                    with torch.no_grad():
                        if device == 'xpu':
                            with torch.xpu.amp.autocast(enabled=True, dtype=DTYPE):
                                old_logits = old_model(imgs)
                        else:
                            old_logits = old_model(imgs)
                    old_soft = torch.log_softmax(old_logits / temperature, dim=1)
                    new_soft = torch.softmax(logits / temperature, dim=1)
                    kd_loss = kd_criterion(old_soft, new_soft) * (temperature ** 2)

                loss = ce_loss + alpha * kd_loss
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total   += labels.size(0)

            acc = correct / total if total > 0 else 0
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    epoch {epoch+1}/{n_epochs}  "
                      f"loss={total_loss/len(train_loader):.3f}  train_acc={acc:.3f}")

        import copy
        old_model = copy.deepcopy(model)

        row = []
        for t, tl in enumerate(test_loaders):
            acc_t = evaluate_task(model, tl, device,
                                  task_classes=dataset.TASK_CLASSES[t])
            row.append(acc_t)
            print(f"  [LwF] After Task {task_id}, Test Task {t} ({task_names[t]}): {acc_t:.4f}")
        R.append(row)

    return R


def _run_icarl_builtin(model, dataset, args, device):
    """iCaRL simplified: CE + distillation + herding exemplars (Rebuffi et al., 2017)."""
    import copy

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()

    buffer_size  = args.buffer_size
    exemplars    = {}
    old_model    = None
    temperature  = 2.0

    test_loaders = dataset.get_test_loaders()
    R = []
    dataset._current_task = 0
    task_names = dataset.get_task_names()

    init_lr = get_task_hp(args, 0)[1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=1e-4)

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        print(f"\n  [iCaRL] Task {task_id}: {task_names[task_id]}  "
              f"(epochs={n_epochs}, lr={lr:.0e}, buffer={buffer_size})")
        train_loader, _ = dataset.get_data_loaders()

        model.train()
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        if old_model is not None:
            old_model.eval()
            for p in old_model.parameters():
                p.requires_grad_(False)

        for epoch in range(n_epochs):
            model.train()
            total_loss = correct = total = 0

            for imgs, labels, _ in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)

                if exemplars:
                    ex_imgs, ex_labels = _sample_exemplars(exemplars, min(32, len(imgs)), device)
                    imgs   = torch.cat([imgs, ex_imgs])
                    labels = torch.cat([labels, ex_labels])

                optimizer.zero_grad()

                if device == 'xpu':
                    with torch.xpu.amp.autocast(enabled=True, dtype=DTYPE):
                        logits = model(imgs)
                else:
                    logits = model(imgs)

                targets = torch.zeros_like(logits).scatter_(
                    1, labels.unsqueeze(1), 1.0)

                if old_model is not None:
                    with torch.no_grad():
                        if device == 'xpu':
                            with torch.xpu.amp.autocast(enabled=True, dtype=DTYPE):
                                old_logits = old_model(imgs)
                        else:
                            old_logits = old_model(imgs)
                    old_classes = list(set(
                        c for t in range(task_id) for c in dataset.TASK_CLASSES[t]))
                    if old_classes:
                        targets[:, old_classes] = torch.sigmoid(
                            old_logits[:, old_classes] / temperature)

                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

                preds = logits.argmax(dim=1)
                correct += (preds == labels[:len(preds)]).sum().item()
                total   += labels[:len(preds)].size(0)
                total_loss += loss.item()

            acc = correct / total if total > 0 else 0
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"    epoch {epoch+1}/{n_epochs}  "
                      f"loss={total_loss/len(train_loader):.3f}  train_acc={acc:.3f}")

        print(f"  [iCaRL] Updating exemplars (buffer={buffer_size})...")
        _update_exemplars_herding(model, train_loader, exemplars,
                                  buffer_size, device, dataset.N_CLASSES)

        old_model = copy.deepcopy(model)

        row = []
        for t, tl in enumerate(test_loaders):
            acc_t = evaluate_task(model, tl, device,
                                  task_classes=dataset.TASK_CLASSES[t])
            row.append(acc_t)
            print(f"  [iCaRL] After Task {task_id}, Test Task {t} ({task_names[t]}): {acc_t:.4f}")
        R.append(row)

    return R


def _sample_exemplars(exemplars, n, device):
    """Random sample of n exemplars from buffer."""
    all_imgs, all_labels = [], []
    for cls_idx, tensors in exemplars.items():
        for t in tensors[:max(1, n // max(len(exemplars), 1))]:
            all_imgs.append(t)
            all_labels.append(cls_idx)
    if not all_imgs:
        return torch.zeros(0), torch.zeros(0, dtype=torch.long)
    imgs   = torch.stack(all_imgs[:n]).to(device)
    labels = torch.tensor(all_labels[:n], dtype=torch.long, device=device)
    return imgs, labels


def _update_exemplars_herding(model, train_loader, exemplars,
                               buffer_size, device, n_classes):
    """Herding exemplar selection (closest to class mean in feature space)."""
    model.eval()

    features_by_class = {}
    samples_by_class  = {}

    with torch.no_grad():
        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device)
            try:
                feats = model.avgpool(model.features(imgs))
                feats = feats.flatten(1)
            except Exception:
                feats = imgs.flatten(1)

            for feat, label, img in zip(feats.cpu(), labels, imgs.cpu()):
                cls = label.item()
                features_by_class.setdefault(cls, []).append(feat)
                samples_by_class.setdefault(cls, []).append(img)

    n_exemplars_per_class = max(1, buffer_size // max(len(samples_by_class), 1))
    exemplars.clear()

    for cls, feats in features_by_class.items():
        feats_t = torch.stack(feats)
        mean    = feats_t.mean(0)

        selected = []
        running_sum = torch.zeros_like(mean)
        candidates  = list(range(len(feats)))

        for _ in range(min(n_exemplars_per_class, len(feats))):
            best_idx, best_dist = -1, float('inf')
            for i in candidates:
                tentative = (running_sum + feats[i]) / (len(selected) + 1)
                dist = (tentative - mean).norm().item()
                if dist < best_dist:
                    best_dist, best_idx = dist, i
            selected.append(best_idx)
            running_sum += feats[best_idx]
            candidates.remove(best_idx)

        exemplars[cls] = [samples_by_class[cls][i] for i in selected]


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
METHODS = {
    'ewc':   _run_ewc_builtin,
    'lwf':   _run_lwf_builtin,
    'icarl': _run_icarl_builtin,
}

SEEDS = [42, 123, 456, 789, 1000]


def parse_args():
    p = argparse.ArgumentParser(
        description='SOTA CL methods on Tomato datasets',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python mammoth_integration/run_mammoth.py --method ewc --runs 5 \\
      --epochs-per-task 0,30,10 --lr-per-task 3e-4,1e-4,5e-5 \\
      --stage1-ckpt checkpoints/stage1/stage1_plantvillage_best.pth
        """
    )
    p.add_argument('--method',        default='ewc',
                   choices=list(METHODS), help='CL method')
    p.add_argument('--runs',          type=int,   default=1)
    p.add_argument('--seed',          type=int,   default=42)
    p.add_argument('--batch-size',    type=int,   default=32,
                   dest='batch_size')

    p.add_argument('--epochs-per-task',
                   default='50,30,10', dest='epochs_per_task',
                   help='Epochs per task, comma-separated (default: 50,30,10)')
    p.add_argument('--lr-per-task',
                   default='3e-4,1e-4,5e-5', dest='lr_per_task',
                   help='LR per task, comma-separated (default: 3e-4,1e-4,5e-5)')

    p.add_argument('--n-epochs',      type=int,   default=None, dest='n_epochs',
                   help='(deprecated) Single epoch count. Use --epochs-per-task')
    p.add_argument('--lr',            type=float, default=None,
                   help='(deprecated) Single LR. Use --lr-per-task')

    p.add_argument('--ewc-lambda',    type=float, default=0.4,  dest='ewc_lambda')
    p.add_argument('--lwf-alpha',     type=float, default=0.5,  dest='lwf_alpha')
    p.add_argument('--lwf-temperature', type=float, default=2.0, dest='lwf_temperature')
    p.add_argument('--buffer-size',   type=int,   default=500,  dest='buffer_size')

    p.add_argument('--stage1-ckpt',   type=str,   default=None, dest='stage1_ckpt',
                   help='Path to Stage 1 checkpoint for warm-start (Variant A)')

    args = p.parse_args()

    args.epochs_list = [int(x)   for x in args.epochs_per_task.split(',')]
    args.lr_list     = [float(x) for x in args.lr_per_task.split(',')]

    if args.n_epochs is not None:
        args.epochs_list = [args.n_epochs] * 3
    if args.lr is not None:
        args.lr_list = [args.lr] * 3

    args.n_epochs = args.epochs_list[0]
    args.lr       = args.lr_list[0]

    return args


def get_task_hp(args, task_id: int):
    """Return (n_epochs, lr) for a given task."""
    n_epochs = args.epochs_list[task_id] if task_id < len(args.epochs_list) else args.epochs_list[-1]
    lr       = args.lr_list[task_id]     if task_id < len(args.lr_list)     else args.lr_list[-1]
    return n_epochs, lr


def run_one(args, seed: int, run_id: int) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    dataset = SequentialTomato(args)
    model   = build_model(n_classes=dataset.N_CLASSES,
                          pretrained=(not bool(args.stage1_ckpt)))

    if args.stage1_ckpt:
        model = load_stage1_weights(model, args.stage1_ckpt)

    print(f"\n{'='*60}")
    print(f"  Method: {args.method.upper()}  |  Seed: {seed}  |  Device: {DEVICE}")
    print(f"  Epochs per task: {args.epochs_list}  |  LR per task: {args.lr_list}")
    print(f"  Batch size: {args.batch_size}")
    print(f"{'='*60}")

    t0 = time.time()
    R  = METHODS[args.method](model, dataset, args, DEVICE)
    elapsed = time.time() - t0

    T = len(R)
    final_accs = {f'task{t}': R[T-1][t] for t in range(T)}
    avg_acc    = sum(final_accs.values()) / T

    bwt, forgetting = compute_cl_metrics(R)
    avg_f = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0

    task_names = dataset.get_task_names()
    result = {
        'run_id':    run_id,
        'seed':      seed,
        'method':    args.method,
        'device':    DEVICE,
        'elapsed_s': round(elapsed, 1),
        'accuracy':  {task_names[t]: round(R[T-1][t] * 100, 5) for t in range(T)},
        'avg_acc':   round(avg_acc * 100, 5),
        'bwt':       round(bwt * 100, 5),
        'forgetting': {task_names[i]: round(v * 100, 5) for i, v in forgetting.items()},
        'avg_forgetting': round(avg_f * 100, 5),
        'R_matrix':  [[round(v * 100, 3) for v in row] for row in R],
    }

    print(f"\n{'─'*50}")
    print(f"  Results (run {run_id}):")
    for t, name in enumerate(task_names):
        print(f"    {name}: {R[T-1][t]*100:.2f}%")
    print(f"  Avg Acc: {avg_acc*100:.2f}%  |  BWT: {bwt*100:.2f}%  "
          f"|  Avg F: {avg_f*100:.2f}%")
    print(f"  Elapsed: {elapsed:.0f}s")

    return result


def main():
    args = parse_args()
    seeds = SEEDS[:args.runs] if args.runs > 1 else [args.seed]

    all_results = []
    for i, seed in enumerate(seeds, start=1):
        try:
            res = run_one(args, seed, i)
            all_results.append(res)
        except Exception as e:
            print(f"\n[ERROR] Run {i} failed: {e}")
            traceback.print_exc()

    if len(all_results) > 1:
        task_names = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
        print(f"\n{'='*60}")
        print(f"  SUMMARY: {args.method.upper()} ({len(all_results)} runs)")
        print(f"{'='*60}")
        for name in task_names:
            vals = [r['accuracy'][name] for r in all_results if name in r['accuracy']]
            if vals:
                m, s = np.mean(vals), np.std(vals, ddof=1)
                print(f"  {name}: {m:.2f}% +/- {s:.2f}%")
        bwts = [r['bwt'] for r in all_results]
        print(f"  BWT: {np.mean(bwts):.2f}% +/- {np.std(bwts, ddof=1):.2f}%")

    out_path = RESULTS_DIR / f"{args.method}_results.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Results saved: {out_path}")

    return all_results


if __name__ == '__main__':
    main()
