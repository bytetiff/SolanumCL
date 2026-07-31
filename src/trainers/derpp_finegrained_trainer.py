"""DER++ runner for fine-grained image Class-IL datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.data.finegrained_cil import (
    DATASET_TOTAL_CLASSES,
    STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    dataset_root,
    default_n_tasks,
    get_finegrained_tasks,
    make_finegrained_class_splits,
    make_finegrained_dense_label_map,
)
from src.trainers.derpp_cifar100_trainer import FEAT_DIM, run_derpp_cifar100
from src.trainers.bias_correction import resolve_bic_capacities

SUPPORTED_DERPP_FINEGRAINED_DATASETS = ("cub200", "stanford_cars")


def _normalize_dataset(dataset: str) -> str:
    if dataset not in SUPPORTED_DERPP_FINEGRAINED_DATASETS:
        raise ValueError("dataset must be one of: cub200, stanford_cars")
    return dataset


def make_derpp_finegrained_protocol(
    *,
    dataset: str,
    root: Path,
    n_tasks: int,
    buffer_size: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
    alpha: float,
    beta: float,
    device: str,
    class_order: str = "sequential",
    class_order_seed: Optional[int] = None,
    stanford_cars_split_policy: str = STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    split_seed: int = 42,
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    head_alignment_steps: int = 100,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment: bool = False,
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    weight_alignment: bool = False,
    bias_correction: bool = False,
    bic_val_ratio: float = 0.1,
    bic_epochs: int = 200,
    bic_lr: float = 0.01,
    bic_batch_size: int = 128,
) -> dict:
    dataset = _normalize_dataset(dataset)
    if adaptive_head_alignment:
        post_task_head_alignment = True
    if head_alignment_steps < 0:
        raise ValueError("head_alignment_steps must be non-negative")
    if adaptive_head_alignment and head_alignment_gap_high <= head_alignment_gap_low:
        raise ValueError("head_alignment_gap_high must be greater than head_alignment_gap_low")
    if bias_correction and weight_alignment:
        raise ValueError("BiC and weight alignment are mutually exclusive in v1")
    if bias_correction and post_task_head_alignment:
        raise ValueError("BiC and post-task head alignment are mutually exclusive in v1")
    head_alignment_mode = (
        "adaptive_gap_train"
        if adaptive_head_alignment
        else ("fixed" if post_task_head_alignment else "none")
    )
    replay_capacity, bic_val_capacity = resolve_bic_capacities(
        buffer_size,
        bias_correction,
        bic_val_ratio,
    )
    total_classes = DATASET_TOTAL_CLASSES[dataset]
    normalized_order_seed = None if class_order == "sequential" else (
        0 if class_order_seed is None else class_order_seed
    )
    task_raw_class_ids = make_finegrained_class_splits(
        n_tasks=n_tasks,
        total_classes=total_classes,
        class_order=class_order,
        class_order_seed=normalized_order_seed,
        dataset_name=dataset,
    )
    dense_label_map = make_finegrained_dense_label_map(task_raw_class_ids)
    task_class_ids = [
        [dense_label_map[int(class_id)] for class_id in split]
        for split in task_raw_class_ids
    ]
    if dataset == "cub200":
        split_policy = "official_train_test_split"
    elif stanford_cars_split_policy == "official_train_test":
        split_policy = "official_train_test_split"
    elif stanford_cars_split_policy == "official_class_folders":
        split_policy = "official_class_folders"
    else:
        split_policy = "internal_stratified_train0.70"
    return {
        "method": f"derpp_{dataset}",
        "dataset": dataset,
        "dataset_root": str(root),
        "split_policy": split_policy,
        "split_seed": (
            split_seed
            if dataset == "stanford_cars"
            and stanford_cars_split_policy == "internal_stratified_train"
            else None
        ),
        "official_test_labels": dataset == "cub200"
        or (
            dataset == "stanford_cars"
            and stanford_cars_split_policy
            in ("official_train_test", "official_class_folders")
        ),
        "task_order": (
            "sequential_class_ids"
            if class_order == "sequential"
            else f"shuffled_class_ids_seed_{normalized_order_seed}"
        ),
        "class_order": class_order,
        "class_order_seed": normalized_order_seed,
        "n_tasks": n_tasks,
        "classes_per_task": len(task_class_ids[0]),
        "class_count_total": total_classes,
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_raw_class_ids,
        "label_mode": "dense_by_task_order",
        "backbone": "convnext_tiny",
        "pretraining": "imagenet1k",
        "feature_dim": FEAT_DIM,
        "feature_extractor": "frozen",
        "classifier": "growing_linear_head",
        "buffer": "feature_reservoir_with_logits",
        "buffer_size": buffer_size,
        "replay_capacity_effective": replay_capacity,
        "n_epochs": n_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "alpha": alpha,
        "beta": beta,
        "device": device,
        "calibrate_diagonal": calibrate_diagonal,
        "calibration_steps": calibration_steps if calibrate_diagonal else 0,
        "calibration_lr": (lr if calibration_lr is None else calibration_lr),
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
        "weight_alignment": weight_alignment,
        "weight_alignment_method": (
            "cvpr2020_mean_weight_norm"
            if weight_alignment
            else None
        ),
        "weight_alignment_scope": (
            "new_class_weights_only"
            if weight_alignment
            else None
        ),
        "weight_alignment_bias": (
            "unchanged"
            if weight_alignment
            else None
        ),
        "bias_correction": bias_correction,
        "bias_correction_method": "cvpr2019_bic" if bias_correction else None,
        "bic_val_ratio": bic_val_ratio if bias_correction else None,
        "bic_val_capacity": bic_val_capacity if bias_correction else 0,
        "bic_epochs": bic_epochs if bias_correction else 0,
        "bic_lr": bic_lr if bias_correction else None,
        "bic_batch_size": bic_batch_size if bias_correction else None,
    }


def run_derpp_finegrained(
    *,
    dataset: str,
    run_id: int = 1,
    seed: int = 42,
    root: Optional[Path] = None,
    buffer_size: int = 5000,
    n_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
    alpha: float = 0.5,
    beta: float = 0.5,
    device: str = "xpu",
    n_tasks: Optional[int] = None,
    class_order: str = "sequential",
    class_order_seed: Optional[int] = None,
    stanford_cars_split_policy: str = STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    split_seed: int = 42,
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    head_alignment_steps: int = 100,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment: bool = False,
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    weight_alignment: bool = False,
    bias_correction: bool = False,
    bic_val_ratio: float = 0.1,
    bic_epochs: int = 200,
    bic_lr: float = 0.01,
    bic_batch_size: int = 128,
) -> dict:
    dataset = _normalize_dataset(dataset)
    root = dataset_root(dataset) if root is None else Path(root)
    n_tasks = default_n_tasks(dataset) if n_tasks is None else n_tasks
    tasks = get_finegrained_tasks(
        dataset,
        root=root,
        n_tasks=n_tasks,
        class_order=class_order,
        class_order_seed=class_order_seed,
        stanford_cars_split_policy=stanford_cars_split_policy,
        split_seed=split_seed,
        label_mode="dense",
    )
    return run_derpp_cifar100(
        run_id=run_id,
        seed=seed,
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        alpha=alpha,
        beta=beta,
        device=device,
        n_tasks=n_tasks,
        calibrate_diagonal=calibrate_diagonal,
        calibration_steps=calibration_steps,
        calibration_lr=calibration_lr,
        post_task_head_alignment=post_task_head_alignment,
        head_alignment_steps=head_alignment_steps,
        head_alignment_lr=head_alignment_lr,
        adaptive_head_alignment=adaptive_head_alignment,
        head_alignment_gap_low=head_alignment_gap_low,
        head_alignment_gap_high=head_alignment_gap_high,
        weight_alignment=weight_alignment,
        bias_correction=bias_correction,
        bic_val_ratio=bic_val_ratio,
        bic_epochs=bic_epochs,
        bic_lr=bic_lr,
        bic_batch_size=bic_batch_size,
        tasks_override=tasks,
        method_name=f"derpp_{dataset}",
        dataset_name=dataset,
    )
