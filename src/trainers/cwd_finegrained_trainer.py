"""Protocol-adapted CwD runner for fine-grained image Class-IL datasets."""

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
from src.trainers.cwd_cifar100_trainer import run_cwd_cifar100
from src.trainers.derpp_cifar100_trainer import FEAT_DIM

SUPPORTED_CWD_FINEGRAINED_DATASETS = ("cub200", "stanford_cars")


def _normalize_dataset(dataset: str) -> str:
    if dataset not in SUPPORTED_CWD_FINEGRAINED_DATASETS:
        raise ValueError("dataset must be one of: cub200, stanford_cars")
    return dataset


def make_cwd_finegrained_protocol(
    *,
    dataset: str,
    root: Path,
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
) -> dict:
    dataset = _normalize_dataset(dataset)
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
    total_classes = DATASET_TOTAL_CLASSES[dataset]
    normalized_order_seed = (
        None
        if class_order == "sequential"
        else (0 if class_order_seed is None else class_order_seed)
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
        "method": f"cwd_{dataset}",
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


def run_cwd_finegrained(
    *,
    dataset: str,
    run_id: int = 1,
    seed: int = 42,
    root: Optional[Path] = None,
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
    return run_cwd_cifar100(
        run_id=run_id,
        seed=seed,
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        ce_weight=ce_weight,
        consistency_weight=consistency_weight,
        war_weight=war_weight,
        temperature=temperature,
        replay_ratio=replay_ratio,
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
        tasks_override=tasks,
        method_name=f"cwd_{dataset}",
        dataset_name=dataset,
    )


