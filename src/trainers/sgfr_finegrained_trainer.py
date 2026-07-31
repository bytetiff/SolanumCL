"""SGFR runner for fine-grained image Class-IL datasets."""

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
from src.trainers.sgfr_cifar100_trainer import (
    SUPPORTED_BACKBONES,
    _adaptive_head_alignment_lr,
    _adaptive_head_alignment_steps,
    _backbone_feature_dim,
    _validate_head_alignment_gap_source,
    run_sgfr_cifar100,
)
from src.utils.train_logger import TrainLogger


SUPPORTED_FINEGRAINED_DATASETS = ("cub200", "stanford_cars")


def _normalize_dataset(dataset: str) -> str:
    if dataset not in SUPPORTED_FINEGRAINED_DATASETS:
        raise ValueError("dataset must be one of: cub200, stanford_cars")
    return dataset


def make_sgfr_finegrained_protocol(
    *,
    dataset: str,
    root: Path,
    budget: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
    replay_ratio: float,
    lambda_replay: float,
    k_star: int,
    strategy: str,
    device: str,
    n_tasks: int,
    backbone: str = "convnext_tiny",
    class_order: str = "sequential",
    class_order_seed: Optional[int] = None,
    stanford_cars_split_policy: str = STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    split_seed: int = 42,
    replay_loss_scope: str = "old",
    new_loss_scope: str = "task",
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: float = 3e-4,
    post_task_head_alignment: bool = False,
    adaptive_head_alignment: bool = False,
    head_alignment_steps: int = 200,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment_lr: bool = False,
    head_alignment_lr_low: Optional[float] = None,
    head_alignment_lr_high: Optional[float] = None,
    head_alignment_gap_source: str = "test",
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    margin_weight: float = 0.7,
    boundary_ratio: float = 0.2,
    margin_gate_gap_threshold: float = 20.0,
    margin_gate_gap_low: float = 10.0,
    margin_gate_gap_high: float = 35.0,
) -> dict:
    dataset = _normalize_dataset(dataset)
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")
    if strategy == "soft_gated_boundary_spectral" and margin_gate_gap_high <= margin_gate_gap_low:
        raise ValueError("margin_gate_gap_high must be greater than margin_gate_gap_low")
    if adaptive_head_alignment:
        post_task_head_alignment = True
    if post_task_head_alignment:
        _validate_head_alignment_gap_source(head_alignment_gap_source)
    if adaptive_head_alignment:
        _adaptive_head_alignment_steps(
            gap=head_alignment_gap_low,
            gap_low=head_alignment_gap_low,
            gap_high=head_alignment_gap_high,
            max_steps=head_alignment_steps,
        )
    if adaptive_head_alignment_lr and not adaptive_head_alignment:
        raise ValueError("adaptive_head_alignment_lr requires adaptive_head_alignment")
    resolved_head_alignment_lr = head_alignment_lr if head_alignment_lr is not None else calibration_lr
    resolved_lr_low = (
        head_alignment_lr_low if head_alignment_lr_low is not None else resolved_head_alignment_lr
    )
    resolved_lr_high = (
        head_alignment_lr_high if head_alignment_lr_high is not None else resolved_head_alignment_lr
    )
    if adaptive_head_alignment_lr:
        _adaptive_head_alignment_lr(0.0, resolved_lr_low, resolved_lr_high)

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
    margin_score_type = (
        "abs_boundary_rank"
        if strategy in (
            "boundary_spectral",
            "gated_boundary_spectral",
            "soft_gated_boundary_spectral",
        )
        else "low_margin_rank"
    )
    if dataset == "cub200":
        split_policy = "official_train_test_split"
    elif stanford_cars_split_policy == "official_train_test":
        split_policy = "official_train_test_split"
    elif stanford_cars_split_policy == "official_class_folders":
        split_policy = "official_class_folders"
    else:
        split_policy = "internal_stratified_train0.70"
    protocol = {
        "method": f"sgfr_{dataset}",
        "dataset": dataset,
        "dataset_root": root,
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
        "backbone": backbone,
        "pretraining": "imagenet1k",
        "feature_dim": _backbone_feature_dim(backbone),
        "feature_extractor": "frozen",
        "head": "expanding_linear",
        "budget": budget,
        "budget_unit": "per_class",
        "strategy": strategy,
        "replay_balance": "task",
        "replay_loss_scope": replay_loss_scope,
        "new_loss_scope": new_loss_scope,
        "margin_score_scope": "seen",
        "margin_score_type": margin_score_type,
        "margin_weight": margin_weight,
        "boundary_ratio": boundary_ratio,
        "calibrate_diagonal": calibrate_diagonal,
        "calibration_steps": calibration_steps,
        "calibration_lr": calibration_lr,
        "post_task_head_alignment": post_task_head_alignment,
        "adaptive_head_alignment": adaptive_head_alignment,
        "head_alignment_mode": (
            "adaptive_gap_lr"
            if adaptive_head_alignment and adaptive_head_alignment_lr
            else "adaptive_gap"
            if adaptive_head_alignment
            else ("fixed" if post_task_head_alignment else "none")
        ),
        "head_alignment_steps": head_alignment_steps,
        "head_alignment_lr": resolved_head_alignment_lr,
        "adaptive_head_alignment_lr": adaptive_head_alignment_lr,
        "head_alignment_lr_low": resolved_lr_low,
        "head_alignment_lr_high": resolved_lr_high,
        "head_alignment_gap_source": head_alignment_gap_source,
        "head_alignment_gap_low": head_alignment_gap_low,
        "head_alignment_gap_high": head_alignment_gap_high,
        "epochs": n_epochs,
        "batch_size": batch_size,
        "lr": lr,
        "k_star": k_star,
        "replay_ratio": replay_ratio,
        "lambda_replay": lambda_replay,
        "device": device,
    }
    if strategy == "gated_boundary_spectral":
        protocol.update(
            {
                "margin_gate_type": "masked_global_gap",
                "margin_gate_gap_threshold": margin_gate_gap_threshold,
            }
        )
    elif strategy == "soft_gated_boundary_spectral":
        protocol.update(
            {
                "margin_gate_type": "soft_masked_global_gap",
                "margin_gate_gap_low": margin_gate_gap_low,
                "margin_gate_gap_high": margin_gate_gap_high,
            }
        )
    return protocol


def run_sgfr_finegrained(
    *,
    dataset: str,
    run_id: int = 1,
    seed: int = 42,
    root: Optional[Path] = None,
    budget: int = 50,
    n_epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-4,
    replay_ratio: float = 0.3,
    lambda_replay: float = 2.0,
    k_star: int = 5,
    strategy: str = "spectral_weighted",
    device: str = "xpu",
    n_tasks: Optional[int] = None,
    backbone: str = "convnext_tiny",
    class_order: str = "sequential",
    class_order_seed: Optional[int] = None,
    stanford_cars_split_policy: str = STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    split_seed: int = 42,
    replay_loss_scope: str = "old",
    new_loss_scope: str = "task",
    calibrate_diagonal: bool = False,
    calibration_steps: int = 200,
    calibration_lr: Optional[float] = None,
    post_task_head_alignment: bool = False,
    adaptive_head_alignment: bool = False,
    head_alignment_steps: int = 200,
    head_alignment_lr: Optional[float] = None,
    adaptive_head_alignment_lr: bool = False,
    head_alignment_lr_low: Optional[float] = None,
    head_alignment_lr_high: Optional[float] = None,
    head_alignment_gap_source: str = "test",
    head_alignment_gap_low: float = 10.0,
    head_alignment_gap_high: float = 35.0,
    margin_weight: float = 0.7,
    boundary_ratio: float = 0.2,
    margin_gate_gap_threshold: float = 20.0,
    margin_gate_gap_low: float = 10.0,
    margin_gate_gap_high: float = 35.0,
    save_dir: Optional[Path] = None,
    logger: Optional[TrainLogger] = None,
) -> dict:
    dataset = _normalize_dataset(dataset)
    root = dataset_root(dataset) if root is None else Path(root)
    n_tasks = default_n_tasks(dataset) if n_tasks is None else n_tasks
    calibration_lr = lr if calibration_lr is None else calibration_lr
    if adaptive_head_alignment:
        post_task_head_alignment = True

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
    protocol = make_sgfr_finegrained_protocol(
        dataset=dataset,
        root=root,
        budget=budget,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        replay_ratio=replay_ratio,
        lambda_replay=lambda_replay,
        k_star=k_star,
        strategy=strategy,
        device=device,
        n_tasks=n_tasks,
        backbone=backbone,
        class_order=class_order,
        class_order_seed=class_order_seed,
        stanford_cars_split_policy=stanford_cars_split_policy,
        split_seed=split_seed,
        replay_loss_scope=replay_loss_scope,
        new_loss_scope=new_loss_scope,
        calibrate_diagonal=calibrate_diagonal,
        calibration_steps=calibration_steps,
        calibration_lr=calibration_lr,
        post_task_head_alignment=post_task_head_alignment,
        adaptive_head_alignment=adaptive_head_alignment,
        head_alignment_steps=head_alignment_steps,
        head_alignment_lr=head_alignment_lr,
        adaptive_head_alignment_lr=adaptive_head_alignment_lr,
        head_alignment_lr_low=head_alignment_lr_low,
        head_alignment_lr_high=head_alignment_lr_high,
        head_alignment_gap_source=head_alignment_gap_source,
        head_alignment_gap_low=head_alignment_gap_low,
        head_alignment_gap_high=head_alignment_gap_high,
        margin_weight=margin_weight,
        boundary_ratio=boundary_ratio,
        margin_gate_gap_threshold=margin_gate_gap_threshold,
        margin_gate_gap_low=margin_gate_gap_low,
        margin_gate_gap_high=margin_gate_gap_high,
    )
    return run_sgfr_cifar100(
        run_id=run_id,
        seed=seed,
        budget=budget,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        replay_ratio=replay_ratio,
        lambda_replay=lambda_replay,
        k_star=k_star,
        strategy=strategy,
        device=device,
        n_tasks=n_tasks,
        backbone=backbone,
        class_order=class_order,
        class_order_seed=class_order_seed,
        replay_loss_scope=replay_loss_scope,
        new_loss_scope=new_loss_scope,
        calibrate_diagonal=calibrate_diagonal,
        calibration_steps=calibration_steps,
        calibration_lr=calibration_lr,
        post_task_head_alignment=post_task_head_alignment,
        adaptive_head_alignment=adaptive_head_alignment,
        head_alignment_steps=head_alignment_steps,
        head_alignment_lr=head_alignment_lr,
        adaptive_head_alignment_lr=adaptive_head_alignment_lr,
        head_alignment_lr_low=head_alignment_lr_low,
        head_alignment_lr_high=head_alignment_lr_high,
        head_alignment_gap_source=head_alignment_gap_source,
        head_alignment_gap_low=head_alignment_gap_low,
        head_alignment_gap_high=head_alignment_gap_high,
        margin_weight=margin_weight,
        boundary_ratio=boundary_ratio,
        margin_gate_gap_threshold=margin_gate_gap_threshold,
        margin_gate_gap_low=margin_gate_gap_low,
        margin_gate_gap_high=margin_gate_gap_high,
        tasks_override=tasks,
        protocol_config_override=protocol,
        method_name=f"sgfr_{dataset}",
        dataset_name=dataset,
        save_dir=save_dir,
        logger=logger,
    )
