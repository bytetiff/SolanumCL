from __future__ import annotations

import random as _rnd
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.cwd_common import (
    CwDFeatureBuffer,
    extract_teacher_logits,
    replay_only_calibrate_cwd_head,
    train_task_cwd,
)
from src.trainers.derpp_head_alignment import (
    _adaptive_head_alignment_steps,
    _evaluate_head_features_detailed,
)
from src.trainers.derpp_leafnet_trainer import (
    FEAT_DIM,
    LEAFNET_ROOT,
    LEAFNET_TASKS,
    TOMATO_PREFIX,
    _GrowingHead,
    _assign_labels,
    _clone_head_state,
    _evaluate,
    _evaluate_detailed,
    _extract_features,
    _load_backbone,
    _restore_head_state,
    _scan_leafnet_prefix,
    _stratified_split,
)
from src.trainers.sgfr_cifar100_trainer import _summarize_margin_boundary_crossing


def _validate_cwd_leafnet_config(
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
    head_alignment_mode = (
        "adaptive_gap_train"
        if adaptive_head_alignment
        else ("fixed" if post_task_head_alignment else "none")
    )
    return post_task_head_alignment, head_alignment_mode


def make_cwd_leafnet_protocol(
    *,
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
    imagenet_only: bool = True,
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
    post_task_head_alignment, head_alignment_mode = _validate_cwd_leafnet_config(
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
    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_classes = sorted({cls for _, cls in tomato_raw})
    task_class_names = [tomato_classes]
    task_prefixes = [TOMATO_PREFIX]
    for _task_name, prefixes in LEAFNET_TASKS:
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_class_names.append(sorted({cls for _, cls in raw}))
        task_prefixes.append(list(prefixes))

    task_names = ["Tomato"] + [name for name, _prefixes in LEAFNET_TASKS]
    return {
        "method": "cwd_leafnet",
        "dataset": "leafnet",
        "dataset_root": str(LEAFNET_ROOT),
        "task_order": "tomato_then_leafnet_tasks",
        "n_tasks": len(task_names),
        "task_names": task_names,
        "task_prefixes": task_prefixes,
        "task_class_names": task_class_names,
        "class_count_total": sum(len(names) for names in task_class_names),
        "label_mode": "dense_incremental_by_task_order",
        "backbone": "convnext_tiny",
        "pretraining": "imagenet1k" if imagenet_only else "tomato_stage1",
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
        "imagenet_only": imagenet_only,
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


def run_cwd_leafnet(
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
    imagenet_only: bool = True,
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
) -> dict:
    _rnd.seed(seed)
    torch.manual_seed(seed)
    post_task_head_alignment, head_alignment_mode = _validate_cwd_leafnet_config(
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

    if save_dir:
        save_dir = Path(save_dir) / f"run_{run_id:02d}"
        save_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    le = IncrementalLabelEncoder(normalize=False)

    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_cls = sorted({class_name for _, class_name in tomato_raw})
    le.fit_new(tomato_cls)
    tomato_data = _assign_labels(tomato_raw, le)
    tomato_train, _, tomato_test = _stratified_split(tomato_data, seed=seed)

    model = _load_backbone(device, imagenet_only=imagenet_only)
    buffer = CwDFeatureBuffer(capacity=buffer_size, seed=seed)
    head = _GrowingHead(feat_dim=FEAT_DIM, n_classes=len(tomato_cls))

    all_task_names: List[str] = ["Tomato"]
    all_test_data: Dict[int, List] = {0: tomato_test}
    T = 1 + len(LEAFNET_TASKS)
    R: List[List[Optional[float]]] = [[None] * T for _ in range(T)]
    task_class_ids_seen: List[List[int]] = [list(le.task_class_ids[0])]
    task_train_counts: List[int] = [len(tomato_train)]
    task_test_counts: List[int] = [len(tomato_test)]
    task_masked_diagonal: Dict[str, float] = {}
    global_diagonal_gap: Dict[str, float] = {}
    task_margin_diagonal: Dict[str, float] = {}
    task_positive_margin_rate: Dict[str, float] = {}
    calibrated_diagonal: Dict[str, float] = {}
    calibrated_diagonal_gain: Dict[str, float] = {}
    calibrated_margin_crossing: Dict[str, dict] = {}
    head_alignment_records: Dict[str, dict] = {}
    task_times: Dict[str, float] = {}

    def finish_task(
        *,
        j: int,
        task_name: str,
        train_samples: List,
        test_samples: List,
        current_class_ids: List[int],
    ) -> None:
        nonlocal head
        t_task = time.time()
        feats, lbls = _extract_features(model, train_samples, device, batch_size)
        train_task_cwd(
            head=head,
            buffer=buffer,
            feats=feats,
            labels=lbls,
            seen_class_ids=list(range(head.n_classes)),
            n_epochs=n_epochs,
            batch_size=batch_size,
            lr=lr,
            ce_weight=ce_weight,
            consistency_weight=consistency_weight,
            war_weight=war_weight,
            temperature=temperature,
            replay_ratio=replay_ratio,
            current_class_ids=current_class_ids,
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
            allowed_class_ids=current_class_ids,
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
            head_alignment_records[task_name] = {
                "mode": head_alignment_mode,
                "requested_max_steps": requested_steps,
                "effective_steps": effective_steps,
                "gate_scale": round(float(gate_scale), 6),
                "gap_low": head_alignment_gap_low if adaptive_head_alignment else None,
                "gap_high": head_alignment_gap_high if adaptive_head_alignment else None,
                "gap_source": "current_task_train",
                "pre_alignment_train_diagonal": round(
                    float(pre_align_train_strict["accuracy"]),
                    3,
                ),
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

        strict_now = _evaluate_detailed(head, model, test_samples, device, batch_size)
        acc_now = strict_now["accuracy"]
        R[j][j] = round(acc_now, 3)
        plasticity[task_name] = round(acc_now, 3)
        task_margin_diagonal[task_name] = round(float(strict_now["mean_margin"]), 5)
        task_positive_margin_rate[task_name] = round(
            float(strict_now["positive_margin_rate"]),
            3,
        )
        masked_now = _evaluate_detailed(
            head,
            model,
            test_samples,
            device,
            batch_size,
            allowed_class_ids=current_class_ids,
        )
        masked_acc = masked_now["accuracy"]
        task_masked_diagonal[task_name] = round(masked_acc, 3)
        global_diagonal_gap[task_name] = round(masked_acc - acc_now, 3)
        print(
            f"  R[{j}][{j}] ({task_name}): {acc_now:.2f}%  "
            f"masked={masked_acc:.2f}%  gap={masked_acc-acc_now:.2f} pp  "
            f"|buf|={len(buffer)}"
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
                cal_now = _evaluate_detailed(head, model, test_samples, device, batch_size)
            finally:
                _restore_head_state(head, head_state)
            cal_acc = cal_now["accuracy"]
            calibrated_diagonal[task_name] = round(cal_acc, 3)
            calibrated_diagonal_gain[task_name] = round(cal_acc - acc_now, 3)
            calibrated_margin_crossing[task_name] = _summarize_margin_boundary_crossing(
                strict_now["margins"],
                cal_now["margins"],
            )
            crossing = calibrated_margin_crossing[task_name]
            print(
                f"  R_cal[{j}][{j}] ({task_name}): {cal_acc:.2f}%  "
                f"gain={cal_acc-acc_now:+.2f} pp  "
                f"net_cross={crossing.get('net_crossing', 0.0):+.2f} pp"
            )

        for i in range(j):
            prev_name = all_task_names[i]
            acc_i = _evaluate(head, model, all_test_data[i], device, batch_size)
            R[i][j] = round(acc_i, 3)
            print(f"  R[{i}][{j}] ({prev_name}): {acc_i:.2f}%")
        task_times[task_name] = round(time.time() - t_task, 1)

    plasticity: Dict[str, float] = {}
    print(f"\n[Run {run_id}] Task 1/{T}: Tomato  (n_classes={len(tomato_cls)})")
    finish_task(
        j=0,
        task_name="Tomato",
        train_samples=tomato_train,
        test_samples=tomato_test,
        current_class_ids=list(le.task_class_ids[0]),
    )

    for task_idx, (task_name, prefixes) in enumerate(LEAFNET_TASKS):
        j = task_idx + 1
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        task_cls = sorted({class_name for _, class_name in raw})
        le.fit_new(task_cls)
        labeled = _assign_labels(raw, le)
        train_samples, _, test_samples = _stratified_split(labeled, seed=seed)

        all_task_names.append(task_name)
        all_test_data[j] = test_samples
        task_class_ids_seen.append([int(c) for c in le.task_class_ids[j]])
        task_train_counts.append(len(train_samples))
        task_test_counts.append(len(test_samples))
        head.expand(len(task_cls))

        print(
            f"\n[Run {run_id}] Task {j+1}/{T}: {task_name}  "
            f"(train={len(train_samples)}, test={len(test_samples)}, "
            f"n_new={len(task_cls)}, head={head.n_classes})"
        )
        finish_task(
            j=j,
            task_name=task_name,
            train_samples=train_samples,
            test_samples=test_samples,
            current_class_ids=[int(c) for c in le.task_class_ids[j]],
        )

    T_done = len(all_task_names)
    accuracy = {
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
        name = all_task_names[i]
        peak = max(R[i][k] for k in range(i, T_done) if R[i][k] is not None)
        final = R[i][T_done - 1]
        forgetting[name] = round(max(0.0, peak - final), 3)
    avg_forgetting = sum(forgetting.values()) / len(forgetting) if forgetting else 0.0
    mean_gap = (
        sum(global_diagonal_gap.values()) / len(global_diagonal_gap)
        if global_diagonal_gap
        else 0.0
    )

    d_value = None
    bwt_cal = None
    bwt_cal_per_task = None
    net_crossing = None
    if calibrate_diagonal and calibrated_diagonal:
        d_vals = list(calibrated_diagonal_gain.values())
        d_value = sum(d_vals) / len(d_vals)
        bwt_cal_per_task = {}
        bwt_cal_vals = []
        for i in range(T_done - 1):
            key = all_task_names[i]
            if key in calibrated_diagonal and R[i][T_done - 1] is not None:
                val = R[i][T_done - 1] - calibrated_diagonal[key]
                bwt_cal_per_task[key] = round(val, 3)
                bwt_cal_vals.append(val)
        bwt_cal = sum(bwt_cal_vals) / len(bwt_cal_vals) if bwt_cal_vals else None
        net_vals = [
            crossing.get("net_crossing")
            for crossing in calibrated_margin_crossing.values()
            if isinstance(crossing, dict) and crossing.get("net_crossing") is not None
        ]
        net_crossing = sum(net_vals) / len(net_vals) if net_vals else None

    elapsed = time.time() - t_start
    print(f"\n[Run {run_id}] Done in {elapsed/60:.1f} min")
    print(f"  Avg={avg_acc:.2f}%  BWT={bwt:+.2f}%  FM={avg_forgetting:.2f}%")
    if calibrate_diagonal:
        print(
            f"  Gap={mean_gap:.2f} pp  "
            f"D={d_value if d_value is not None else 0.0:+.2f} pp  "
            f"BWT_cal={bwt_cal if bwt_cal is not None else 0.0:+.2f} pp"
        )
    print(f"  Buffer: {len(buffer)}/{buffer_size} samples")

    return {
        "method": "cwd_leafnet",
        "dataset": "leafnet",
        "run_id": run_id,
        "seed": seed,
        "imagenet_only": imagenet_only,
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
        "head_alignment_gap_low": (
            head_alignment_gap_low if adaptive_head_alignment else None
        ),
        "head_alignment_gap_high": (
            head_alignment_gap_high if adaptive_head_alignment else None
        ),
        "head_alignment_gap_source": (
            "current_task_train" if post_task_head_alignment else None
        ),
        "head_alignment": head_alignment_records,
        "elapsed_s": round(elapsed, 1),
        "accuracy": accuracy,
        "avg_acc": round(avg_acc, 5),
        "bwt": round(bwt, 3),
        "mean_diagonal_gap": round(mean_gap, 5),
        "D": round(d_value, 5) if d_value is not None else None,
        "D_all_tasks": round(d_value, 5) if d_value is not None else None,
        "BWT_cal": round(bwt_cal, 5) if bwt_cal is not None else None,
        "net_crossing": round(net_crossing, 5) if net_crossing is not None else None,
        "net_crossing_all_tasks": (
            round(net_crossing, 5) if net_crossing is not None else None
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
        "avg_forgetting": round(avg_forgetting, 3),
        "plasticity_per_task": plasticity,
        "training_time_per_task": task_times,
        "buffer_fill": len(buffer),
        "buffer_class_counts": buffer.class_counts,
        "task_names": all_task_names,
        "task_class_ids": task_class_ids_seen,
        "task_train_counts": task_train_counts,
        "task_test_counts": task_test_counts,
        "R_matrix": R,
    }


