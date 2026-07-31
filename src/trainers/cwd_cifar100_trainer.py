from __future__ import annotations

import random as _rnd
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.cifar100_cil import (
    CIFAR100_ROOT,
    N_CLASSES,
    get_cifar100_tasks,
    make_cifar100_class_splits,
    make_cifar100_dense_label_map,
)
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.cwd_common import (
    CwDFeatureBuffer,
    extract_teacher_logits,
    replay_only_calibrate_cwd_head,
    train_task_cwd,
)
from src.trainers.derpp_cifar100_trainer import (
    FEAT_DIM,
    _clone_head_state,
    _evaluate_c100,
    _evaluate_c100_detailed,
    _extract_features_c100,
    _load_backbone,
    _restore_head_state,
)
from src.trainers.derpp_head_alignment import (
    _adaptive_head_alignment_steps,
    _evaluate_head_features_detailed,
)
from src.trainers.derpp_leafnet_trainer import _GrowingHead
from src.trainers.sgfr_cifar100_trainer import _summarize_margin_boundary_crossing


def _resolve_head_alignment_mode(
    post_task_head_alignment: bool,
    adaptive_head_alignment: bool,
) -> str:
    if adaptive_head_alignment:
        return "adaptive_gap_train"
    if post_task_head_alignment:
        return "fixed"
    return "none"


def _validate_cwd_config(
    *,
    ce_weight: float,
    consistency_weight: float,
    war_weight: float,
    temperature: float,
    replay_ratio: float,
    post_task_head_alignment: bool,
    adaptive_head_alignment: bool,
    head_alignment_steps: int,
    head_alignment_gap_low: float,
    head_alignment_gap_high: float,
) -> tuple[bool, str]:
    if ce_weight < 0 or consistency_weight < 0 or war_weight < 0:
        raise ValueError("ce_weight, consistency_weight, and war_weight must be non-negative")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if replay_ratio < 0:
        raise ValueError("replay_ratio must be non-negative")
    if adaptive_head_alignment:
        post_task_head_alignment = True
    if head_alignment_steps < 0:
        raise ValueError("head_alignment_steps must be non-negative")
    if adaptive_head_alignment and head_alignment_gap_high <= head_alignment_gap_low:
        raise ValueError("head_alignment_gap_high must be greater than head_alignment_gap_low")
    return post_task_head_alignment, _resolve_head_alignment_mode(
        post_task_head_alignment,
        adaptive_head_alignment,
    )


def make_cwd_cifar100_protocol(
    *,
    n_tasks: int,
    buffer_size: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
    ce_weight: float,
    consistency_weight: float,
    war_weight: float,
    temperature: float,
    replay_ratio: float,
    device: str,
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    head_alignment_steps: int = 100,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment: bool = False,
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
) -> dict:
    post_task_head_alignment, head_alignment_mode = _validate_cwd_config(
        ce_weight=ce_weight,
        consistency_weight=consistency_weight,
        war_weight=war_weight,
        temperature=temperature,
        replay_ratio=replay_ratio,
        post_task_head_alignment=post_task_head_alignment,
        adaptive_head_alignment=adaptive_head_alignment,
        head_alignment_steps=head_alignment_steps,
        head_alignment_gap_low=head_alignment_gap_low,
        head_alignment_gap_high=head_alignment_gap_high,
    )
    task_raw_class_ids = make_cifar100_class_splits(
        n_tasks=n_tasks,
        total_classes=N_CLASSES,
        class_order="sequential",
        class_order_seed=None,
    )
    dense_label_map = make_cifar100_dense_label_map(task_raw_class_ids)
    task_class_ids = [
        [dense_label_map[int(class_id)] for class_id in split]
        for split in task_raw_class_ids
    ]
    return {
        "method": "cwd_cifar100",
        "dataset": "cifar100",
        "dataset_root": str(CIFAR100_ROOT),
        "task_order": "sequential_fine_labels",
        "class_order": "sequential",
        "class_order_seed": None,
        "n_tasks": n_tasks,
        "classes_per_task": len(task_class_ids[0]),
        "class_count_total": N_CLASSES,
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_raw_class_ids,
        "label_mode": "dense_by_task_order",
        "backbone": "convnext_tiny",
        "pretraining": "imagenet1k",
        "feature_dim": FEAT_DIM,
        "feature_extractor": "frozen",
        "classifier": "growing_linear_head",
        "buffer": "cwd_feature_buffer_with_teacher_logits",
        "buffer_size": buffer_size,
        "memory_retrieval": "uniform_feature_replay",
        "memory_update": "class_balanced_class_mean_pruning",
        "loss": "cross_entropy_plus_replay_consistency_plus_weight_alignment",
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "ce_weight": ce_weight,
        "consistency_weight": consistency_weight,
        "war_weight": war_weight,
        "temperature": temperature,
        "replay_ratio": replay_ratio,
        "device": device,
        "calibrate_diagonal": calibrate_diagonal,
        "calibration_steps": calibration_steps if calibrate_diagonal else 0,
        "calibration_lr": lr if calibration_lr is None else calibration_lr,
        "calibration_target": "temporary_replay_only_linear_head",
        "post_task_head_alignment": post_task_head_alignment,
        "head_alignment_mode": head_alignment_mode,
        "head_alignment_steps": head_alignment_steps if post_task_head_alignment else 0,
        "head_alignment_lr": (
            (lr if head_alignment_lr is None else head_alignment_lr)
            if post_task_head_alignment
            else None
        ),
        "adaptive_head_alignment": adaptive_head_alignment,
        "head_alignment_gap_low": head_alignment_gap_low if adaptive_head_alignment else None,
        "head_alignment_gap_high": head_alignment_gap_high if adaptive_head_alignment else None,
        "head_alignment_gap_source": (
            "current_task_train"
            if post_task_head_alignment
            else None
        ),
    }


def run_cwd_cifar100(
    run_id: int = 1,
    seed: int = 42,
    buffer_size: int = 5000,
    n_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
    ce_weight: float = 1.0,
    consistency_weight: float = 1.0,
    war_weight: float = 0.1,
    temperature: float = 2.0,
    replay_ratio: float = 1.0,
    device: str = "xpu",
    n_tasks: int = 10,
    save_dir: Optional[Path] = None,
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    head_alignment_steps: int = 100,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment: bool = False,
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    tasks_override: Optional[Sequence[Dict]] = None,
    method_name: str = "cwd_cifar100",
    dataset_name: str = "cifar100",
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)

    post_task_head_alignment, head_alignment_mode = _validate_cwd_config(
        ce_weight=ce_weight,
        consistency_weight=consistency_weight,
        war_weight=war_weight,
        temperature=temperature,
        replay_ratio=replay_ratio,
        post_task_head_alignment=post_task_head_alignment,
        adaptive_head_alignment=adaptive_head_alignment,
        head_alignment_steps=head_alignment_steps,
        head_alignment_gap_low=head_alignment_gap_low,
        head_alignment_gap_high=head_alignment_gap_high,
    )
    head_alignment_lr_value = lr if head_alignment_lr is None else head_alignment_lr

    t_start = time.time()
    tasks = (
        list(tasks_override)
        if tasks_override is not None
        else get_cifar100_tasks(CIFAR100_ROOT, n_tasks=n_tasks)
    )
    n_tasks = len(tasks)
    le = IncrementalLabelEncoder(normalize=False)
    model = _load_backbone(device, imagenet_only=True)
    buffer = CwDFeatureBuffer(capacity=buffer_size, seed=seed)

    n_first = len(tasks[0]["class_ids"])
    head = _GrowingHead(feat_dim=FEAT_DIM, n_classes=n_first)

    T = n_tasks
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    all_test_ds: Dict[int, object] = {}
    task_names: List[str] = []
    plasticity: Dict[str, float] = {}
    task_times: Dict[str, float] = {}
    task_class_ids_seen: List[List[int]] = []
    task_raw_class_ids_seen: List[List[int]] = []
    task_train_counts: List[int] = []
    task_test_counts: List[int] = []
    task_masked_diagonal: Dict[str, float] = {}
    global_diagonal_gap: Dict[str, float] = {}
    task_margin_diagonal: Dict[str, float] = {}
    task_positive_margin_rate: Dict[str, float] = {}
    calibrated_diagonal: Dict[str, float] = {}
    calibrated_diagonal_gain: Dict[str, float] = {}
    calibrated_margin_crossing: Dict[str, dict] = {}
    head_alignment_records: Dict[str, dict] = {}

    for j, task in enumerate(tasks):
        t_task = time.time()
        name = f"task_{j:02d}"
        task_names.append(name)
        all_test_ds[j] = task["test_ds"]
        task_class_ids_seen.append([int(c) for c in task["class_ids"]])
        task_raw_class_ids_seen.append([int(c) for c in task.get("raw_class_ids", task["class_ids"])])
        task_train_counts.append(len(task["train_ds"]))
        task_test_counts.append(len(task["test_ds"]))

        le.fit_new(task["class_names"])
        if j > 0:
            head.expand(len(task["class_ids"]))
        seen_class_ids = list(range(head.n_classes))

        print(
            f"\n[Run {run_id}] Task {j+1}/{T}: "
            f"classes {task['class_ids'][0]}-{task['class_ids'][-1]}  "
            f"head={head.n_classes}"
        )

        feats, lbls = _extract_features_c100(model, task["train_ds"], device, batch_size)
        train_task_cwd(
            head=head,
            buffer=buffer,
            feats=feats,
            labels=lbls,
            seen_class_ids=seen_class_ids,
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            ce_weight=ce_weight,
            consistency_weight=consistency_weight,
            war_weight=war_weight,
            temperature=temperature,
            replay_ratio=replay_ratio,
            current_class_ids=[int(c) for c in task["class_ids"]],
            device=device,
        )

        pre_align_train_strict = _evaluate_head_features_detailed(
            head,
            feats,
            lbls,
            device,
            batch_size=256,
        )
        pre_align_train_masked = _evaluate_head_features_detailed(
            head,
            feats,
            lbls,
            device,
            batch_size=256,
            allowed_class_ids=[int(c) for c in task["class_ids"]],
        )
        pre_align_train_gap = (
            pre_align_train_masked["accuracy"] - pre_align_train_strict["accuracy"]
        )
        teacher_logits = extract_teacher_logits(head, feats, device, batch_size=256)
        buffer.add_batch(feats, lbls, teacher_logits)

        if post_task_head_alignment:
            requested_steps = int(head_alignment_steps)
            if adaptive_head_alignment:
                effective_steps, gate_scale = _adaptive_head_alignment_steps(
                    pre_align_train_gap,
                    head_alignment_gap_low,
                    head_alignment_gap_high,
                    requested_steps,
                )
                log_mode = "adaptive"
            else:
                effective_steps = requested_steps
                gate_scale = 1.0 if effective_steps > 0 else 0.0
                log_mode = "fixed"
            head_alignment_records[name] = {
                "mode": head_alignment_mode,
                "requested_max_steps": requested_steps,
                "effective_steps": effective_steps,
                "gate_scale": round(float(gate_scale), 6),
                "gap_low": head_alignment_gap_low if adaptive_head_alignment else None,
                "gap_high": head_alignment_gap_high if adaptive_head_alignment else None,
                "gap_source": "current_task_train",
                "pre_alignment_train_diagonal": round(float(pre_align_train_strict["accuracy"]), 3),
                "pre_alignment_train_masked_diagonal": round(
                    float(pre_align_train_masked["accuracy"]),
                    3,
                ),
                "pre_alignment_train_gap": round(float(pre_align_train_gap), 3),
                "lr": round(float(head_alignment_lr_value), 10),
            }
            replay_only_calibrate_cwd_head(
                head=head,
                buffer=buffer,
                steps=effective_steps,
                batch_size=batch_size,
                lr=head_alignment_lr_value,
                device=device,
            )
            print(
                f"  head-align  mode={log_mode}  "
                f"steps={effective_steps}/{requested_steps}  "
                f"gap_train={pre_align_train_gap:.2f} pp  "
                f"scale={gate_scale:.2f}  lr={head_alignment_lr_value:g}"
            )
        del feats, lbls

        strict_now = _evaluate_c100_detailed(head, model, task["test_ds"], device, batch_size)
        acc_now = strict_now["accuracy"]
        plasticity[name] = round(acc_now, 3)
        R[j][j] = round(acc_now, 3)
        task_margin_diagonal[name] = round(float(strict_now["mean_margin"]), 5)
        task_positive_margin_rate[name] = round(float(strict_now["positive_margin_rate"]), 3)

        masked_now = _evaluate_c100_detailed(
            head,
            model,
            task["test_ds"],
            device,
            batch_size,
            allowed_class_ids=[int(c) for c in task["class_ids"]],
        )
        masked_acc = masked_now["accuracy"]
        task_masked_diagonal[name] = round(masked_acc, 3)
        global_diagonal_gap[name] = round(masked_acc - acc_now, 3)
        print(
            f"  R[{j}][{j}]: {acc_now:.2f}%  masked={masked_acc:.2f}% "
            f"gap={masked_acc-acc_now:.2f} pp  |buf|={len(buffer)}"
        )

        if calibrate_diagonal:
            head_state = _clone_head_state(head)
            try:
                replay_only_calibrate_cwd_head(
                    head=head,
                    buffer=buffer,
                    steps=calibration_steps,
                    batch_size=batch_size,
                    lr=lr if calibration_lr is None else calibration_lr,
                    device=device,
                )
                cal_now = _evaluate_c100_detailed(head, model, task["test_ds"], device, batch_size)
            finally:
                _restore_head_state(head, head_state)
            cal_acc = cal_now["accuracy"]
            calibrated_diagonal[name] = round(cal_acc, 3)
            calibrated_diagonal_gain[name] = round(cal_acc - acc_now, 3)
            calibrated_margin_crossing[name] = _summarize_margin_boundary_crossing(
                strict_now["margins"],
                cal_now["margins"],
            )
            crossing = calibrated_margin_crossing[name]
            print(
                f"  R_cal[{j}][{j}]: {cal_acc:.2f}%  "
                f"gain={cal_acc-acc_now:+.2f} pp  "
                f"net_cross={crossing.get('net_crossing', 0.0):+.2f} pp"
            )

        for i in range(j):
            acc_i = _evaluate_c100(head, model, all_test_ds[i], device, batch_size)
            R[i][j] = round(acc_i, 3)
            print(f"  R[{i}][{j}] ({task_names[i]}): {acc_i:.2f}%")

        task_times[name] = round(time.time() - t_task, 1)

    T_done = len(task_names)
    accuracy = {task_names[i]: round(R[i][T_done - 1], 3) for i in range(T_done)}
    avg_acc = sum(accuracy.values()) / T_done
    bwt_vals = [
        R[i][T_done - 1] - R[i][i]
        for i in range(T_done - 1)
        if R[i][T_done - 1] is not None and R[i][i] is not None
    ]
    bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else 0.0

    forgetting: Dict[str, float] = {}
    for i in range(T_done - 1):
        peak = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done - 1]
        forgetting[task_names[i]] = round(max(0.0, peak - final), 3)
    avg_fm = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0
    mean_gap = sum(global_diagonal_gap.values()) / len(global_diagonal_gap) if global_diagonal_gap else 0.0

    d_value = None
    d_all_tasks = None
    bwt_cal = None
    bwt_cal_per_task = None
    net_crossing = None
    net_crossing_all_tasks = None
    if calibrate_diagonal and calibrated_diagonal:
        d_all_vals = list(calibrated_diagonal_gain.values())
        d_all_tasks = sum(d_all_vals) / len(d_all_vals) if d_all_vals else None
        d_vals = [
            calibrated_diagonal_gain[task_names[i]]
            for i in range(T_done - 1)
            if task_names[i] in calibrated_diagonal_gain
        ]
        d_value = sum(d_vals) / len(d_vals) if d_vals else None
        bwt_cal_per_task = {}
        bwt_cal_vals = []
        for i in range(T_done - 1):
            key = task_names[i]
            if key in calibrated_diagonal and R[i][T_done - 1] is not None:
                val = R[i][T_done - 1] - calibrated_diagonal[key]
                bwt_cal_per_task[key] = round(val, 3)
                bwt_cal_vals.append(val)
        bwt_cal = sum(bwt_cal_vals) / len(bwt_cal_vals) if bwt_cal_vals else None
        net_vals = [
            calibrated_margin_crossing[task_names[i]].get("net_crossing")
            for i in range(T_done - 1)
            if task_names[i] in calibrated_margin_crossing
            and isinstance(calibrated_margin_crossing[task_names[i]], dict)
            and calibrated_margin_crossing[task_names[i]].get("net_crossing") is not None
        ]
        net_crossing = sum(net_vals) / len(net_vals) if net_vals else None
        net_all_vals = [
            c.get("net_crossing")
            for c in calibrated_margin_crossing.values()
            if isinstance(c, dict) and c.get("net_crossing") is not None
        ]
        net_crossing_all_tasks = sum(net_all_vals) / len(net_all_vals) if net_all_vals else None

    elapsed = time.time() - t_start
    print(f"\n[Run {run_id}] Done in {elapsed/60:.1f} min")
    print(f"  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  FM={avg_fm:.2f}%")

    return {
        "method": method_name,
        "dataset": dataset_name,
        "run_id": run_id,
        "seed": seed,
        "n_tasks": n_tasks,
        "buffer_size": buffer_size,
        "n_epochs": n_epochs,
        "lr": lr,
        "ce_weight": ce_weight,
        "consistency_weight": consistency_weight,
        "war_weight": war_weight,
        "temperature": temperature,
        "replay_ratio": replay_ratio,
        "device": device,
        "calibrate_diagonal": calibrate_diagonal,
        "calibration_steps": calibration_steps if calibrate_diagonal else 0,
        "calibration_lr": round(lr if calibration_lr is None else calibration_lr, 10),
        "post_task_head_alignment": post_task_head_alignment,
        "head_alignment_mode": head_alignment_mode,
        "head_alignment_steps": head_alignment_steps if post_task_head_alignment else 0,
        "head_alignment_lr": (
            round(float(head_alignment_lr_value), 10)
            if post_task_head_alignment
            else None
        ),
        "adaptive_head_alignment": adaptive_head_alignment,
        "head_alignment_gap_low": head_alignment_gap_low if adaptive_head_alignment else None,
        "head_alignment_gap_high": head_alignment_gap_high if adaptive_head_alignment else None,
        "head_alignment_gap_source": "current_task_train" if post_task_head_alignment else None,
        "head_alignment": head_alignment_records,
        "elapsed_s": round(elapsed, 1),
        "accuracy": accuracy,
        "avg_acc": round(avg_acc, 5),
        "bwt": round(bwt, 3),
        "mean_diagonal_gap": round(mean_gap, 5),
        "D": round(d_value, 5) if d_value is not None else None,
        "D_all_tasks": round(d_all_tasks, 5) if d_all_tasks is not None else None,
        "BWT_cal": round(bwt_cal, 5) if bwt_cal is not None else None,
        "net_crossing": round(net_crossing, 5) if net_crossing is not None else None,
        "net_crossing_all_tasks": (
            round(net_crossing_all_tasks, 5)
            if net_crossing_all_tasks is not None
            else None
        ),
        "BWT_cal_per_task": bwt_cal_per_task,
        "calibrated_diagonal": calibrated_diagonal,
        "calibrated_diagonal_gain": calibrated_diagonal_gain,
        "calibrated_margin_crossing": calibrated_margin_crossing,
        "task_masked_diagonal": task_masked_diagonal,
        "global_diagonal_gap": global_diagonal_gap,
        "task_margin_diagonal": task_margin_diagonal,
        "task_positive_margin_rate": task_positive_margin_rate,
        "forgetting": forgetting,
        "avg_forgetting": round(avg_fm, 3),
        "plasticity_per_task": plasticity,
        "training_time_per_task": task_times,
        "buffer_fill": len(buffer),
        "buffer_class_counts": buffer.class_counts,
        "task_names": task_names,
        "task_class_ids": task_class_ids_seen,
        "task_raw_class_ids": task_raw_class_ids_seen,
        "task_train_counts": task_train_counts,
        "task_test_counts": task_test_counts,
        "R_matrix": R,
    }


