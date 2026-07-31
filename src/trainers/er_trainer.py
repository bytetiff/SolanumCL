"""Experience Replay wrappers over the shared linear-head replay trainer."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.data.finegrained_cil import STANFORD_CARS_DEFAULT_SPLIT_POLICY
from src.trainers.derpp_cifar100_trainer import (
    make_derpp_cifar100_protocol,
    run_derpp_cifar100,
)
from src.trainers.derpp_finegrained_trainer import (
    make_derpp_finegrained_protocol,
    run_derpp_finegrained,
)
from src.trainers.derpp_leafnet_trainer import (
    make_derpp_leafnet_protocol,
    run_derpp_leafnet,
)

ER_ALPHA = 0.0
ER_BETA = 1.0


def _mark_er_protocol(protocol: dict, method: str) -> dict:
    out = dict(protocol)
    out.update(
        {
            "method": method,
            "training_objective": "masked_ce_new_task_plus_replay_ce_old_classes",
            "distillation": "none",
            "dark_experience_replay": False,
            "replay_ce_weight": ER_BETA,
            "der_mse_weight": ER_ALPHA,
            "buffer": "feature_reservoir",
        }
    )
    out["alpha"] = ER_ALPHA
    out["beta"] = ER_BETA
    return out


def _mark_er_result(result: dict, method: str) -> dict:
    result["method"] = method
    result["alpha"] = ER_ALPHA
    result["beta"] = ER_BETA
    result["training_objective"] = "masked_ce_new_task_plus_replay_ce_old_classes"
    result["distillation"] = "none"
    result["dark_experience_replay"] = False
    return result


def make_er_cifar100_protocol(
    *,
    n_tasks: int,
    buffer_size: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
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
    weight_alignment: bool = False,
    bias_correction: bool = False,
    bic_val_ratio: float = 0.1,
    bic_epochs: int = 200,
    bic_lr: float = 0.01,
    bic_batch_size: int = 128,
) -> dict:
    protocol = make_derpp_cifar100_protocol(
        n_tasks=n_tasks,
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        alpha=ER_ALPHA,
        beta=ER_BETA,
        device=device,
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
    )
    return _mark_er_protocol(protocol, "er_cifar100")


def run_er_cifar100(
    *,
    run_id: int = 1,
    seed: int = 42,
    buffer_size: int = 5000,
    n_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
    device: str = "xpu",
    n_tasks: int = 10,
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
    result = run_derpp_cifar100(
        run_id=run_id,
        seed=seed,
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        alpha=ER_ALPHA,
        beta=ER_BETA,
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
        method_name="er_cifar100",
        dataset_name="cifar100",
    )
    return _mark_er_result(result, "er_cifar100")


def make_er_finegrained_protocol(
    *,
    dataset: str,
    root: Path,
    n_tasks: int,
    buffer_size: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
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
    protocol = make_derpp_finegrained_protocol(
        dataset=dataset,
        root=root,
        n_tasks=n_tasks,
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        alpha=ER_ALPHA,
        beta=ER_BETA,
        device=device,
        class_order=class_order,
        class_order_seed=class_order_seed,
        stanford_cars_split_policy=stanford_cars_split_policy,
        split_seed=split_seed,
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
    )
    return _mark_er_protocol(protocol, f"er_{dataset}")


def run_er_finegrained(
    *,
    dataset: str,
    run_id: int = 1,
    seed: int = 42,
    root: Optional[Path] = None,
    buffer_size: int = 5000,
    n_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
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
    result = run_derpp_finegrained(
        dataset=dataset,
        run_id=run_id,
        seed=seed,
        root=root,
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        alpha=ER_ALPHA,
        beta=ER_BETA,
        device=device,
        n_tasks=n_tasks,
        class_order=class_order,
        class_order_seed=class_order_seed,
        stanford_cars_split_policy=stanford_cars_split_policy,
        split_seed=split_seed,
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
    )
    return _mark_er_result(result, f"er_{dataset}")


def make_er_leafnet_protocol(
    *,
    buffer_size: int,
    n_epochs: int,
    batch_size: int,
    lr: float,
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
    weight_alignment: bool = False,
    bias_correction: bool = False,
    bic_val_ratio: float = 0.1,
    bic_epochs: int = 200,
    bic_lr: float = 0.01,
    bic_batch_size: int = 128,
) -> dict:
    protocol = make_derpp_leafnet_protocol(
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        alpha=ER_ALPHA,
        beta=ER_BETA,
        device=device,
        imagenet_only=imagenet_only,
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
    )
    return _mark_er_protocol(protocol, "er_leafnet")


def run_er_leafnet(
    *,
    run_id: int = 1,
    seed: int = 42,
    buffer_size: int = 5000,
    n_epochs: int = 30,
    batch_size: int = 64,
    lr: float = 3e-4,
    device: str = "xpu",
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
    weight_alignment: bool = False,
    bias_correction: bool = False,
    bic_val_ratio: float = 0.1,
    bic_epochs: int = 200,
    bic_lr: float = 0.01,
    bic_batch_size: int = 128,
) -> dict:
    result = run_derpp_leafnet(
        run_id=run_id,
        seed=seed,
        buffer_size=buffer_size,
        n_epochs=n_epochs,
        batch_size=batch_size,
        lr=lr,
        alpha=ER_ALPHA,
        beta=ER_BETA,
        device=device,
        imagenet_only=imagenet_only,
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
    )
    return _mark_er_result(result, "er_leafnet")
