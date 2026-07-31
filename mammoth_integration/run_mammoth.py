"""
Run SOTA Continual Learning methods on the tomato disease dataset.

Supported methods: ewc, lwf, icarl, ease

Usage (from project root):
    python mammoth_integration/run_mammoth.py --method ewc   --seed 42
    python mammoth_integration/run_mammoth.py --method lwf   --seed 42
    python mammoth_integration/run_mammoth.py --method icarl --seed 42 --buffer-size 500
    python mammoth_integration/run_mammoth.py --method ease  --seed 42 --ease-bottleneck 64

Multiple runs:
    python mammoth_integration/run_mammoth.py --method ewc --runs 5
"""

# ── XPU patch FIRST ───────────────────────────────────────────────────────────
import sys
import os
from pathlib import Path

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

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, MofNCompleteColumn
from rich import box

console = Console()


def _acc_color(v: float) -> str:
    return "green" if v > 70 else "yellow" if v > 50 else "red"


def epoch_progress(tag: str, n_batches_total: int) -> Progress:
    """Progress bar tracked at batch level for smooth real-time feedback."""
    return Progress(
        TextColumn("[cyan]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console, transient=True,
    )


def print_eval(task_names, row):
    tbl = Table(box=box.SIMPLE, show_header=False)
    tbl.add_column("ds", style="dim")
    tbl.add_column("acc", justify="right")
    for name, v in zip(task_names, row):
        tbl.add_row(name, f"[{_acc_color(v*100)}]{v*100:.2f}%[/]")
    console.print(tbl)


def print_run_result(run_id, task_names, R, avg_acc, bwt, elapsed):
    T = len(R)
    tbl = Table(title=f"Run {run_id}", box=box.ROUNDED)
    tbl.add_column("Dataset")
    tbl.add_column("Acc", justify="right")
    for t, name in enumerate(task_names):
        v = R[T-1][t] * 100
        tbl.add_row(name, f"[{_acc_color(v)}]{v:.2f}%[/]")
    tbl.add_row("[bold]Avg[/]", f"[bold]{avg_acc*100:.2f}%[/]")
    tbl.add_row("BWT", f"[{'red' if bwt < 0 else 'green'}]{bwt*100:+.2f}%[/]")
    tbl.add_row("Elapsed", f"{elapsed:.0f}s")
    console.print(tbl)


def print_summary(method, results, task_names):
    tbl = Table(title=f"{method.upper()} - {len(results)} runs", box=box.ROUNDED)
    tbl.add_column("Dataset")
    tbl.add_column("Mean +/- Std", justify="right")
    for name in task_names:
        vals = [r['accuracy'][name] for r in results if name in r['accuracy']]
        m, s = np.mean(vals), np.std(vals, ddof=1)
        tbl.add_row(name, f"[{_acc_color(m)}]{m:.2f} +/- {s:.2f}%[/]")
    bwts = [r['bwt'] for r in results]
    tbl.add_row("BWT", f"{np.mean(bwts):+.2f} +/- {np.std(bwts, ddof=1):.2f}%")
    console.print(Panel(tbl, border_style="green"))

from seq_tomato import SequentialTomato
from src.models.convnext_model import TomatoConvNeXt
from ease_convnext import (TaskAdapterSet, register_adapter_hooks,
                            remove_hooks, compute_prototypes, evaluate_ncm,
                            evaluate_cil_ncm as ease_evaluate_cil)
from inflora_convnext import (TaskLoRASet, SubspaceManager,
                               register_lora_hooks,
                               remove_hooks as lora_remove_hooks,
                               apply_null_space_init, project_gradients,
                               store_task_A,
                               compute_prototypes as lora_compute_prototypes,
                               evaluate_ncm as lora_evaluate_ncm,
                               evaluate_cil_ncm as inflora_evaluate_cil)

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
        console.print(f"  [yellow]! Missing keys:[/] {missing}")
    if unexpected:
        console.print(f"  [yellow]! Unexpected keys:[/] {unexpected}")
    console.print(f"  [green]OK[/] Stage-1 weights loaded: [dim]{ckpt_path}[/]")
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
            with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE) \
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=0.01)

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        console.rule(f"Task {task_id}: {task_names[task_id]}  epochs={n_epochs}  lr={lr:.0e}")
        train_loader, _ = dataset.get_data_loaders()

        model.train()
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        n_batches = len(train_loader)
        with epoch_progress("EWC", n_epochs * n_batches) as prog:
            tid = prog.add_task(f"EWC  task {task_id}  epoch 0/{n_epochs}", total=n_epochs * n_batches)
            for epoch in range(n_epochs):
                model.train()
                total_loss = correct = total = 0

                for imgs, labels, _ in train_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()

                    if device == 'xpu':
                        with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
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
                    prog.update(tid, advance=1)

                acc = correct / total if total > 0 else 0
                prog.update(tid, description=f"EWC  task {task_id}  epoch {epoch+1}/{n_epochs}  loss={total_loss/n_batches:.3f}  acc={acc:.1%}")

        # Compute Fisher information
        console.print(f"  [dim]Computing Fisher for Task {task_id}...[/]")
        model.eval()
        new_fisher = {n: torch.zeros_like(p, device=device)
                      for n, p in model.named_parameters() if p.requires_grad}

        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            if device == 'xpu':
                with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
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
        print_eval(task_names, row)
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=0.01)

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        console.rule(f"Task {task_id}: {task_names[task_id]}  epochs={n_epochs}  lr={lr:.0e}")
        train_loader, _ = dataset.get_data_loaders()

        model.train()
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        if old_model is not None:
            old_model.eval()
            for p in old_model.parameters():
                p.requires_grad_(False)

        n_batches = len(train_loader)
        with epoch_progress("LwF", n_epochs * n_batches) as prog:
            tid = prog.add_task(f"LwF  task {task_id}  epoch 0/{n_epochs}", total=n_epochs * n_batches)
            for epoch in range(n_epochs):
                model.train()
                total_loss = correct = total = 0

                for imgs, labels, _ in train_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()

                    if device == 'xpu':
                        with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                            logits = model(imgs)
                            ce_loss = criterion(logits, labels)
                    else:
                        logits = model(imgs)
                        ce_loss = criterion(logits, labels)

                    kd_loss = torch.tensor(0.0, device=device)
                    if old_model is not None and task_id > 0:
                        with torch.no_grad():
                            if device == 'xpu':
                                with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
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
                    prog.update(tid, advance=1)

                acc = correct / total if total > 0 else 0
                prog.update(tid, description=f"LwF  task {task_id}  epoch {epoch+1}/{n_epochs}  loss={total_loss/n_batches:.3f}  acc={acc:.1%}")

        import copy
        old_model = copy.deepcopy(model)

        row = []
        for t, tl in enumerate(test_loaders):
            acc_t = evaluate_task(model, tl, device,
                                  task_classes=dataset.TASK_CLASSES[t])
            row.append(acc_t)
        print_eval(task_names, row)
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=0.01)

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        console.rule(f"Task {task_id}: {task_names[task_id]}  epochs={n_epochs}  lr={lr:.0e}  buffer={buffer_size}")
        train_loader, _ = dataset.get_data_loaders()

        model.train()
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        if old_model is not None:
            old_model.eval()
            for p in old_model.parameters():
                p.requires_grad_(False)

        n_batches = len(train_loader)
        with epoch_progress("iCaRL", n_epochs * n_batches) as prog:
            tid = prog.add_task(f"iCaRL  task {task_id}  epoch 0/{n_epochs}", total=n_epochs * n_batches)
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
                        with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                            logits = model(imgs)
                    else:
                        logits = model(imgs)

                    targets = torch.zeros_like(logits).scatter_(
                        1, labels.unsqueeze(1), 1.0)

                    if old_model is not None:
                        with torch.no_grad():
                            if device == 'xpu':
                                with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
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
                    prog.update(tid, advance=1)

                acc = correct / total if total > 0 else 0
                prog.update(tid, description=f"iCaRL  task {task_id}  epoch {epoch+1}/{n_epochs}  loss={total_loss/n_batches:.3f}  acc={acc:.1%}")

        console.print(f"  [dim]Updating exemplars (buffer={buffer_size})...[/]")
        _update_exemplars_herding(model, train_loader, exemplars,
                                  buffer_size, device, dataset.N_CLASSES)

        old_model = copy.deepcopy(model)

        row = []
        for t, tl in enumerate(test_loaders):
            acc_t = evaluate_task(model, tl, device,
                                  task_classes=dataset.TASK_CLASSES[t])
            row.append(acc_t)
        print_eval(task_names, row)
        R.append(row)

    return R


def _run_ease_builtin(model, dataset, args, device):
    """
    EASE adapted for ConvNeXt-Tiny (Task-IL).

    Original EASE (CVPR 2024) tested only on ViT — this is the first
    ConvNeXt adaptation in an agri-tech scenario.

    Per task:
      1. Freeze backbone (all params)
      2. Create task-specific adapters for stages 2 & 3 (or --ease-stages)
      3. Train: backbone in eval(), only adapter params update
      4. Compute per-class prototypes via pooler_output → L2-normalise
      5. Evaluate via NCM (nearest class mean, cosine similarity) + task oracle
    """
    ADAPT_STAGES  = tuple(int(s) for s in getattr(args, 'ease_stages', '2,3').split(','))
    BOTTLENECK    = getattr(args, 'ease_bottleneck', 64)

    model = model.to(device)

    # Freeze entire backbone (backbone + classifier head)
    for p in model.parameters():
        p.requires_grad_(False)

    test_loaders = dataset.get_test_loaders()
    task_names   = dataset.get_task_names()
    dataset._current_task = 0

    task_adapter_sets = []   # adapter_set per task (kept for evaluation)
    task_prototypes   = []   # {class_id → Tensor} per task

    R = []

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        train_loader, _ = dataset.get_data_loaders()
        task_classes = dataset.TASK_CLASSES[task_id]

        console.rule(f"Task {task_id}: {task_names[task_id]}  epochs={n_epochs}  lr={lr:.0e}  stages={ADAPT_STAGES}  bottleneck={BOTTLENECK}")

        # Create fresh adapter set for this task
        adapter_set = TaskAdapterSet(ADAPT_STAGES, BOTTLENECK).to(device)
        n_params = adapter_set.n_params()
        console.print(f"  [dim]Adapter params: {n_params:,} (backbone frozen)[/]")

        optimizer = torch.optim.AdamW(
            adapter_set.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(n_epochs, 1), eta_min=1e-6)
        criterion = nn.CrossEntropyLoss()

        # Training — backbone always in eval(), adapters in train()
        hooks = register_adapter_hooks(model, adapter_set, ADAPT_STAGES)

        n_batches = len(train_loader)
        with epoch_progress("EASE", n_epochs * n_batches) as prog:
            tid = prog.add_task(f"EASE  task {task_id}  epoch 0/{n_epochs}", total=n_epochs * n_batches)
            for epoch in range(n_epochs):
                model.eval()
                adapter_set.train()
                total_loss = correct = total = 0

                for imgs, labels, _ in train_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()

                    if device == 'xpu':
                        with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                            logits = model(imgs)      # hooks inject adapter outputs
                            loss   = criterion(logits, labels)
                    else:
                        logits = model(imgs)
                        loss   = criterion(logits, labels)

                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    preds = logits.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total   += labels.size(0)
                    prog.update(tid, advance=1)

                scheduler.step()
                acc = correct / total if total > 0 else 0
                prog.update(tid, description=f"EASE  task {task_id}  epoch {epoch+1}/{n_epochs}  loss={total_loss/n_batches:.3f}  acc={acc:.1%}")

        remove_hooks(hooks)

        # Compute class prototypes (hooks re-registered internally)
        console.print(f"  [dim]Computing prototypes for task {task_id} ({len(task_classes)} classes)...[/]")
        protos = compute_prototypes(model, adapter_set, ADAPT_STAGES,
                                    train_loader, task_classes, device, DTYPE)
        console.print(f"  [dim]Prototypes: {len(protos)} classes, norms ~{torch.stack(list(protos.values())).norm(dim=1).mean():.3f}[/]")

        task_adapter_sets.append(adapter_set)
        task_prototypes.append(protos)

        # Evaluate all tasks seen so far (Class-IL: no task oracle)
        row = []
        for t, tl in enumerate(test_loaders):
            if t <= task_id:
                acc_t = ease_evaluate_cil(
                    model, tl,
                    task_adapter_sets[:task_id + 1],
                    task_prototypes[:task_id + 1],
                    ADAPT_STAGES, device, DTYPE)
            else:
                acc_t = 0.0
            row.append(acc_t)
        print_eval(task_names, row)
        R.append(row)

        # ── Сохранение чекпоинта ─────────────────────────────────────────
        run_id   = getattr(args, 'run_id', 0)
        ckpt_dir = Path(_ROOT) / 'checkpoints' / 'cil' / 'ease' / f'run_{run_id:02d}'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            'adapter_state_dict': adapter_set.state_dict(),
            'prototypes':         {k: v.cpu() for k, v in protos.items()},
            'task_id':            task_id,
            'task_name':          task_names[task_id],
        }, ckpt_dir / f'task{task_id}_{task_names[task_id].lower()}.pth')
        console.print(f"  [dim]Saved task {task_id} adapter + prototypes[/]")

    # Сохраняем backbone (frozen — одинаков для всех задач)
    run_id   = getattr(args, 'run_id', 0)
    ckpt_dir = Path(_ROOT) / 'checkpoints' / 'cil' / 'ease' / f'run_{run_id:02d}'
    torch.save(model.state_dict(), ckpt_dir / 'backbone.pth')
    console.print(f"  [dim]Saved backbone → {ckpt_dir / 'backbone.pth'}[/]")

    return R


def _run_inflora_builtin(model, dataset, args, device):
    """
    InfLoRA adapted for ConvNeXt-Tiny (Task-IL).

    Original InfLoRA (CVPR 2024) tested only on ViT — this is the first
    ConvNeXt adaptation in an agri-tech scenario.

    Per task:
      1. Freeze backbone (all params)
      2. Create task-specific LoRA adapters (pwconv1 + pwconv2, stages 2 & 3)
      3. task>0: initialise A matrices in null space of previous task A subspaces
      4. Train: backbone eval(), only LoRA params update;
                after each backward project grad_A to null space
      5. Store A matrices for future null-space computation
      6. Compute class prototypes (NCM), evaluate with task oracle
    """
    ADAPT_STAGES = tuple(int(s) for s in
                         getattr(args, 'inflora_stages', '2,3').split(','))
    RANK         = getattr(args, 'inflora_rank', 8)

    model = model.to(device)

    # Freeze entire backbone
    for p in model.parameters():
        p.requires_grad_(False)

    subspace_mgr = SubspaceManager()

    test_loaders = dataset.get_test_loaders()
    task_names   = dataset.get_task_names()
    dataset._current_task = 0

    task_lora_sets  = []
    task_prototypes = []
    R = []

    for task_id in range(dataset.N_TASKS):
        n_epochs, lr = get_task_hp(args, task_id)
        train_loader, _ = dataset.get_data_loaders()
        task_classes = dataset.TASK_CLASSES[task_id]

        console.rule(f"Task {task_id}: {task_names[task_id]}  epochs={n_epochs}  lr={lr:.0e}  rank={RANK}  stages={ADAPT_STAGES}")

        lora_set = TaskLoRASet(ADAPT_STAGES, RANK).to(device)

        # Orthogonal init: project A to null space of all previous task A's
        if task_id > 0:
            apply_null_space_init(lora_set, subspace_mgr)

        console.print(f"  [dim]LoRA params: {lora_set.n_params():,} (backbone frozen)[/]")

        optimizer = torch.optim.AdamW(
            lora_set.parameters(), lr=lr, weight_decay=0.01)
        criterion = nn.CrossEntropyLoss()

        hooks = register_lora_hooks(model, lora_set, ADAPT_STAGES)

        n_batches = len(train_loader)
        with epoch_progress("InfLoRA", n_epochs * n_batches) as prog:
            tid = prog.add_task(f"InfLoRA  task {task_id}  epoch 0/{n_epochs}", total=n_epochs * n_batches)
            for epoch in range(n_epochs):
                model.eval()
                lora_set.train()
                total_loss = correct = total = 0

                for imgs, labels, _ in train_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    optimizer.zero_grad()

                    if device == 'xpu':
                        with torch.amp.autocast('xpu', enabled=True, dtype=DTYPE):
                            logits = model(imgs)
                            loss   = criterion(logits, labels)
                    else:
                        logits = model(imgs)
                        loss   = criterion(logits, labels)

                    loss.backward()

                    # Gradient projection: keep A orthogonal to past subspaces
                    if task_id > 0:
                        project_gradients(lora_set, subspace_mgr)

                    optimizer.step()

                    total_loss += loss.item()
                    preds = logits.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    total   += labels.size(0)
                    prog.update(tid, advance=1)

                acc = correct / total if total > 0 else 0
                prog.update(tid, description=f"InfLoRA  task {task_id}  epoch {epoch+1}/{n_epochs}  loss={total_loss/n_batches:.3f}  acc={acc:.1%}")

        lora_remove_hooks(hooks)

        # Store A matrices for next task's null-space computation
        store_task_A(lora_set, subspace_mgr)

        # Compute class prototypes
        console.print(f"  [dim]Computing prototypes ({len(task_classes)} classes)...[/]")
        protos = lora_compute_prototypes(model, lora_set, ADAPT_STAGES,
                                         train_loader, task_classes,
                                         device, DTYPE)
        console.print(f"  [dim]Prototypes: {len(protos)} classes, norms ~{torch.stack(list(protos.values())).norm(dim=1).mean():.3f}[/]")

        task_lora_sets.append(lora_set)
        task_prototypes.append(protos)

        # Evaluate all tasks seen so far (Class-IL: no task oracle)
        row = []
        for t, tl in enumerate(test_loaders):
            if t <= task_id:
                acc_t = inflora_evaluate_cil(
                    model, tl,
                    task_lora_sets[:task_id + 1],
                    task_prototypes[:task_id + 1],
                    ADAPT_STAGES, device, DTYPE)
            else:
                acc_t = 0.0
            row.append(acc_t)
        print_eval(task_names, row)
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
    'ewc':    _run_ewc_builtin,
    'lwf':    _run_lwf_builtin,
    'icarl':  _run_icarl_builtin,
    'ease':   _run_ease_builtin,
    'inflora': _run_inflora_builtin,
}

SEEDS = [42, 123, 456, 789, 1000, 2024, 3141, 9999, 7777, 314]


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
    p.add_argument('--batch-size',    type=int,   default=64,
                   dest='batch_size')

    p.add_argument('--epochs-per-task',
                   default='50,30,10', dest='epochs_per_task',
                   help='Epochs per task, comma-separated (default: 50,30,10)')
    p.add_argument('--lr-per-task',
                   default='3e-4,3e-4,3e-4', dest='lr_per_task',
                   help='LR per task, comma-separated (default: 3e-4,3e-4,3e-4)')

    p.add_argument('--n-epochs',      type=int,   default=None, dest='n_epochs',
                   help='(deprecated) Single epoch count. Use --epochs-per-task')
    p.add_argument('--lr',            type=float, default=None,
                   help='(deprecated) Single LR. Use --lr-per-task')

    p.add_argument('--ewc-lambda',    type=float, default=0.4,  dest='ewc_lambda')
    p.add_argument('--lwf-alpha',     type=float, default=0.5,  dest='lwf_alpha')
    p.add_argument('--lwf-temperature', type=float, default=2.0, dest='lwf_temperature')
    p.add_argument('--buffer-size',   type=int,   default=500,  dest='buffer_size')
    # EASE
    p.add_argument('--ease-bottleneck', type=int, default=64,
                   dest='ease_bottleneck',
                   help='Bottleneck dim for EASE adapters (default: 64)')
    p.add_argument('--ease-stages',   type=str, default='2,3',
                   dest='ease_stages',
                   help='ConvNeXt stages to adapt, comma-separated (default: 2,3)')
    # InfLoRA
    p.add_argument('--inflora-rank',   type=int, default=8,
                   dest='inflora_rank',
                   help='LoRA rank for InfLoRA (default: 8)')
    p.add_argument('--inflora-stages', type=str, default='2,3',
                   dest='inflora_stages',
                   help='ConvNeXt stages to adapt, comma-separated (default: 2,3)')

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
    import io, contextlib
    torch.manual_seed(seed)
    np.random.seed(seed)

    with console.status("[dim]Loading datasets...[/]", spinner="dots"):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dataset = SequentialTomato(args)
            model   = build_model(n_classes=dataset.N_CLASSES,
                                  pretrained=(not bool(args.stage1_ckpt)))

    if args.stage1_ckpt:
        model = load_stage1_weights(model, args.stage1_ckpt)

    task_names = dataset.get_task_names()
    console.print(
        f"  [dim]Tasks: {' → '.join(task_names)}  |  "
        f"Classes: {dataset.N_CLASSES}  |  Device: {DEVICE}[/]"
    )

    console.print(Panel(
        f"[bold]{args.method.upper()}[/]  seed=[cyan]{seed}[/]  device=[cyan]{DEVICE}[/]\n"
        f"epochs={args.epochs_list}  lr={args.lr_list}  batch={args.batch_size}",
        title=f"Run {run_id}", border_style="blue",
    ))

    args.run_id = run_id
    t0 = time.time()
    R  = METHODS[args.method](model, dataset, args, DEVICE)
    elapsed = time.time() - t0

    T = len(R)
    final_accs = {f'task{t}': R[T-1][t] for t in range(T)}
    avg_acc    = sum(final_accs.values()) / T

    bwt, forgetting = compute_cl_metrics(R)
    avg_f = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0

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

    print_run_result(run_id, task_names, R, avg_acc, bwt, elapsed)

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
            console.print(f"\n[bold red]ERROR[/] Run {i} failed: {e}")
            console.print_exception()

    if len(all_results) > 1:
        task_names = ['PlantVillage', 'PlantDoc', 'TomatoVillage']
        print_summary(args.method, all_results, task_names)

    out_path = RESULTS_DIR / f"{args.method}_results.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Results saved: {out_path}")

    return all_results


if __name__ == '__main__':
    main()
