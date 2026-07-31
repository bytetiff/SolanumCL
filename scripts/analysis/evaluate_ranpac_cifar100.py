"""Evaluate RanPAC on Seq-CIFAR-100 frozen-feature Class-IL tasks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from scripts.analysis.evaluate_cifar100_ncm import (  # noqa: E402
    CIFAR100_ROOT,
    N_CLASSES,
    SUPPORTED_BACKBONES,
    _backbone_feature_dim,
    _extract_features,
    _load_cifar100_ncm_backbone,
    _prototype_dataset,
    _resolve_device,
    _seed_everything,
    _summary_stats,
    get_cifar100_tasks,
    make_cifar100_class_splits,
    make_cifar100_dense_label_map,
)
from src.evaluators.frozen_feature_ncm import summarize_r_matrix  # noqa: E402
from src.evaluators.ranpac import RanPACClassifier  # noqa: E402
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol  # noqa: E402


def make_cifar100_ranpac_protocol(
    *,
    backbone: str,
    n_tasks: int,
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    train_transform: str,
    projection_dim: int,
    ridge: float,
    ridge_mode: str,
    activation: str,
    projection_scale: str,
    normalize_input: bool,
) -> dict:
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")
    if train_transform not in ("train", "eval"):
        raise ValueError("train_transform must be one of: train, eval")
    normalized_order_seed = None if class_order == "sequential" else (
        0 if class_order_seed is None else class_order_seed
    )
    task_raw_class_ids = make_cifar100_class_splits(
        n_tasks=n_tasks,
        total_classes=N_CLASSES,
        class_order=class_order,
        class_order_seed=normalized_order_seed,
    )
    dense_label_map = make_cifar100_dense_label_map(task_raw_class_ids)
    task_class_ids = [
        [dense_label_map[int(class_id)] for class_id in split]
        for split in task_raw_class_ids
    ]
    return {
        "method": "ranpac_cifar100",
        "dataset": "cifar100",
        "dataset_root": str(CIFAR100_ROOT),
        "task_order": (
            "sequential_fine_labels"
            if class_order == "sequential"
            else f"shuffled_fine_labels_seed_{normalized_order_seed}"
        ),
        "class_order": class_order,
        "class_order_seed": normalized_order_seed,
        "n_tasks": n_tasks,
        "classes_per_task": len(task_class_ids[0]),
        "class_count_total": N_CLASSES,
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_raw_class_ids,
        "label_mode": "dense_by_task_order",
        "backbone": backbone,
        "pretraining": "imagenet1k",
        "feature_dim": _backbone_feature_dim(backbone),
        "feature_extractor": "frozen",
        "classifier": "ranpac_random_projection_ridge",
        "projection_dim": projection_dim,
        "projection_seed_policy": "run_seed",
        "ridge": ridge,
        "ridge_mode": ridge_mode,
        "activation": activation,
        "projection_scale": projection_scale,
        "normalize_input": normalize_input,
        "train_feature_source": "current_task_train_full",
        "train_transform": train_transform,
        "calibration_status": "not_applicable_analytic_ridge_classifier",
        "batch_size": batch_size,
        "device": device,
    }


def run_cifar100_ranpac(
    *,
    run_id: int,
    seed: int,
    backbone: str,
    n_tasks: int,
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    train_transform: str,
    projection_dim: int,
    ridge: float,
    ridge_mode: str,
    activation: str,
    projection_scale: str,
    normalize_input: bool,
) -> dict:
    _seed_everything(seed)
    device = _resolve_device(device)
    normalized_order_seed = None if class_order == "sequential" else (
        0 if class_order_seed is None else class_order_seed
    )
    tasks = get_cifar100_tasks(
        CIFAR100_ROOT,
        n_tasks=n_tasks,
        class_order=class_order,
        class_order_seed=normalized_order_seed,
        label_mode="dense",
    )
    model = _load_cifar100_ncm_backbone(backbone, device)
    classifier = RanPACClassifier(
        input_dim=_backbone_feature_dim(backbone),
        class_count_total=N_CLASSES,
        projection_dim=projection_dim,
        seed=seed,
        ridge=ridge,
        ridge_mode=ridge_mode,
        activation=activation,
        projection_scale=projection_scale,
        normalize_input=normalize_input,
    )

    test_cache: dict[int, tuple[object, object]] = {}
    r_matrix: list[list[Optional[float]]] = [[None] * len(tasks) for _ in tasks]
    masked_diagonal: dict[str, float] = {}
    diagonal_gap: dict[str, float] = {}
    task_train_counts: dict[str, int] = {}
    task_test_counts: dict[str, int] = {}
    task_names: list[str] = []
    task_class_ids: list[list[int]] = []
    task_raw_class_ids: list[list[int]] = []
    ridge_per_task: dict[str, float] = {}

    t0 = time.time()
    for j, task in enumerate(tasks):
        name = f"task_{j:02d}"
        task_names.append(name)
        class_ids = [int(class_id) for class_id in task["class_ids"]]
        raw_class_ids = [int(class_id) for class_id in task.get("raw_class_ids", class_ids)]
        task_class_ids.append(class_ids)
        task_raw_class_ids.append(raw_class_ids)
        task_train_counts[name] = len(task["train_ds"])
        task_test_counts[name] = len(task["test_ds"])

        train_ds = _prototype_dataset(task["train_ds"], train_transform)
        train_feats, train_labels = _extract_features(model, train_ds, device, batch_size)
        classifier.update(train_feats, train_labels)
        ridge_per_task[name] = round(float(classifier.current_ridge), 8)
        del train_feats, train_labels

        test_cache[j] = _extract_features(model, task["test_ds"], device, batch_size)
        masked_diagonal[name] = round(
            classifier.evaluate(
                test_cache[j][0],
                test_cache[j][1],
                allowed_class_ids=class_ids,
            ),
            3,
        )
        for i in range(j + 1):
            feats_i, labels_i = test_cache[i]
            r_matrix[i][j] = round(classifier.evaluate(feats_i, labels_i), 3)
        diagonal_gap[name] = round(masked_diagonal[name] - float(r_matrix[j][j]), 3)
        print(
            f"task {j + 1:02d}/{len(tasks):02d}  "
            f"global={r_matrix[j][j]:.2f}%  "
            f"masked={masked_diagonal[name]:.2f}%  "
            f"gap={diagonal_gap[name]:.2f} pp  "
            f"ridge={classifier.current_ridge:.2g}  "
            f"seen={len(classifier.seen_classes)}"
        )

    summary = summarize_r_matrix(r_matrix)
    gap_vals = list(diagonal_gap.values())
    return {
        "method": "ranpac_cifar100",
        "run_id": run_id,
        "seed": seed,
        "dataset": "cifar100",
        "dataset_root": str(CIFAR100_ROOT),
        "backbone": backbone,
        "pretraining": "imagenet1k",
        "feature_extractor": "frozen",
        "classifier": "ranpac_random_projection_ridge",
        "projection_dim": projection_dim,
        "ridge": ridge,
        "ridge_mode": ridge_mode,
        "ridge_per_task": ridge_per_task,
        "activation": activation,
        "projection_scale": projection_scale,
        "normalize_input": normalize_input,
        "train_transform": train_transform,
        "classifier_mb": round(classifier.classifier_mb, 3),
        "calibration_status": "not_applicable_analytic_ridge_classifier",
        "D": None,
        "D_all_tasks": None,
        "BWT_cal": None,
        "net_crossing": None,
        "n_tasks": len(tasks),
        "class_order": class_order,
        "class_order_seed": normalized_order_seed,
        "task_names": task_names,
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_raw_class_ids,
        "task_train_counts": task_train_counts,
        "task_test_counts": task_test_counts,
        "masked_diagonal": masked_diagonal,
        "diagonal_gap": diagonal_gap,
        "mean_diagonal_gap": round(float(np.mean(gap_vals)), 5) if gap_vals else 0.0,
        "R_matrix": r_matrix,
        "elapsed_s": round(time.time() - t0, 1),
        **summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RanPAC on Seq-CIFAR-100 frozen features")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--backbone", default="convnext_tiny", choices=list(SUPPORTED_BACKBONES))
    parser.add_argument("--n-tasks", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--class-order", default="sequential", choices=["sequential", "shuffled"])
    parser.add_argument("--class-order-seed", type=int, default=0)
    parser.add_argument("--train-transform", default="eval", choices=["train", "eval"])
    parser.add_argument("--projection-dim", type=int, default=4096)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--ridge-mode", default="fixed", choices=["fixed", "auto"])
    parser.add_argument("--activation", default="relu", choices=["relu", "none"])
    parser.add_argument("--projection-scale", default="sqrt_dim", choices=["sqrt_dim", "source"])
    parser.add_argument("--normalize-input", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.runs <= 0:
        parser.error("--runs must be positive")
    if args.projection_dim < 0:
        parser.error("--projection-dim must be non-negative")
    if args.ridge < 0:
        parser.error("--ridge must be non-negative")

    device = _resolve_device(args.device)
    try:
        protocol_config = make_cifar100_ranpac_protocol(
            backbone=args.backbone,
            n_tasks=args.n_tasks,
            batch_size=args.batch_size,
            device=device,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            train_transform=args.train_transform,
            projection_dim=args.projection_dim,
            ridge=args.ridge,
            ridge_mode=args.ridge_mode,
            activation=args.activation,
            projection_scale=args.projection_scale,
            normalize_input=args.normalize_input,
        )
        protocol_fields = attach_fingerprints(protocol_config)
    except ValueError as exc:
        parser.error(str(exc))

    sfx_parts = [
        args.backbone,
        f"p{args.projection_dim}",
        args.ridge_mode,
        f"ridge{args.ridge:g}",
        args.activation,
    ]
    if args.class_order == "shuffled":
        sfx_parts.append(f"order{args.class_order_seed}")
    exp_sfx = "_".join(sfx_parts)
    save_dir = (
        args.save_dir
        if args.save_dir is not None
        else ROOT / "reports" / "runs" / f"ranpac_cifar100_{exp_sfx}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print("RanPAC Seq-CIFAR-100")
    print(
        f"  config      runs={args.runs}  device={device}  backbone={args.backbone}  "
        f"projection_dim={args.projection_dim}  ridge={args.ridge:g}  "
        f"ridge_mode={args.ridge_mode}"
    )
    print(
        f"  order       class_order={args.class_order}  "
        f"seed={args.class_order_seed if args.class_order == 'shuffled' else 'n/a'}"
    )
    print(f"  save        {save_dir}")

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]
    for run_id, seed in enumerate(seeds, 1):
        out_path = save_dir / f"run_{run_id:02d}_result.json"
        if args.resume and out_path.exists():
            print(f"  skip        run={run_id}  {out_path}")
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            require_matching_protocol(
                existing,
                protocol_fields["protocol_fingerprint"],
                context=str(out_path),
            )
            all_results.append(existing)
            continue

        print(f"\nRun {run_id}/{args.runs}  seed={seed}")
        result = run_cifar100_ranpac(
            run_id=run_id,
            seed=seed,
            backbone=args.backbone,
            n_tasks=args.n_tasks,
            batch_size=args.batch_size,
            device=device,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            train_transform=args.train_transform,
            projection_dim=args.projection_dim,
            ridge=args.ridge,
            ridge_mode=args.ridge_mode,
            activation=args.activation,
            projection_scale=args.projection_scale,
            normalize_input=args.normalize_input,
        )
        result.update(attach_fingerprints(protocol_config, run_id=run_id, seed=seed))
        all_results.append(result)
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"Run done in {result['elapsed_s'] / 60:.1f} min\n"
            f"  metrics     avg_acc={result['avg_acc']:.2f}%  "
            f"bwt={result['bwt']:+.2f}%  fm={result['avg_forgetting']:.2f}%  "
            f"gap={result['mean_diagonal_gap']:.2f} pp\n"
            f"  saved       {out_path}"
        )

    avg_accs = [float(r["avg_acc"]) for r in all_results]
    bwts = [float(r["bwt"]) for r in all_results]
    fms = [float(r["avg_forgetting"]) for r in all_results]
    gaps = [float(r["mean_diagonal_gap"]) for r in all_results]
    summary = {
        "method": f"ranpac_cifar100_{exp_sfx}",
        "runs": args.runs,
        **protocol_fields,
        "avg_acc": _summary_stats(avg_accs),
        "bwt": _summary_stats(bwts),
        "fm": _summary_stats(fms),
        "mean_diagonal_gap": _summary_stats(gaps),
        "D": None,
        "D_all_tasks": None,
        "BWT_cal": None,
        "net_crossing": None,
        "calibration_status": "not_applicable_analytic_ridge_classifier",
        "all_results": all_results,
    }
    summary_path = save_dir / f"ranpac_cifar100_{exp_sfx}_results.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary")
    print(
        f"  metrics     avg_acc={summary['avg_acc']['mean']:.2f} +/- "
        f"{summary['avg_acc']['std']:.2f}%  bwt={summary['bwt']['mean']:+.2f} +/- "
        f"{summary['bwt']['std']:.2f}%  fm={summary['fm']['mean']:.2f} +/- "
        f"{summary['fm']['std']:.2f}%  gap={summary['mean_diagonal_gap']['mean']:.2f} +/- "
        f"{summary['mean_diagonal_gap']['std']:.2f} pp"
    )
    print(f"  saved       {summary_path}")


if __name__ == "__main__":
    main()
