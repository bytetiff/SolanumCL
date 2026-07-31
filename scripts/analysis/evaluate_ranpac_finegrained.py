"""Evaluate RanPAC on fine-grained frozen-feature Class-IL tasks."""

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

from scripts.analysis.evaluate_finegrained_ncm import (  # noqa: E402
    SUPPORTED_BACKBONES,
    _backbone_feature_dim,
    _extract_features_c100,
    _has_official_test_labels,
    _load_sgfr_cifar100_backbone,
    _mean_std,
    _resolve_device,
    _seed_everything,
    _split_policy_name,
    dataset_root,
    default_n_tasks,
    get_finegrained_tasks,
)
from src.evaluators.frozen_feature_ncm import summarize_r_matrix  # noqa: E402
from src.evaluators.ranpac import RanPACClassifier  # noqa: E402
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol  # noqa: E402


def make_finegrained_ranpac_protocol(
    *,
    dataset: str,
    root: Optional[Path],
    n_tasks: Optional[int],
    backbone: str,
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    stanford_cars_split_policy: str,
    split_seed: int,
    projection_dim: int,
    ridge: float,
    ridge_mode: str,
    activation: str,
    projection_scale: str,
    normalize_input: bool,
) -> dict:
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")
    root = dataset_root(dataset) if root is None else Path(root)
    n_tasks = default_n_tasks(dataset) if n_tasks is None else n_tasks
    normalized_order_seed = None if class_order == "sequential" else (
        0 if class_order_seed is None else class_order_seed
    )
    tasks = get_finegrained_tasks(
        dataset,
        root=root,
        n_tasks=n_tasks,
        class_order=class_order,
        class_order_seed=normalized_order_seed,
        stanford_cars_split_policy=stanford_cars_split_policy,
        split_seed=split_seed,
        label_mode="dense",
    )
    task_class_ids = [
        [int(class_id) for class_id in task["class_ids"]]
        for task in tasks
    ]
    task_raw_class_ids = [
        [int(class_id) for class_id in task.get("raw_class_ids", task["class_ids"])]
        for task in tasks
    ]
    return {
        "method": f"ranpac_{dataset}",
        "dataset": dataset,
        "dataset_root": str(root),
        "task_order": (
            "sequential_class_ids"
            if class_order == "sequential"
            else f"shuffled_class_ids_seed_{normalized_order_seed}"
        ),
        "class_order": class_order,
        "class_order_seed": normalized_order_seed,
        "n_tasks": len(tasks),
        "classes_per_task": len(task_class_ids[0]),
        "class_count_total": sum(len(split) for split in task_class_ids),
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_raw_class_ids,
        "label_mode": "dense_by_task_order",
        "split_policy": _split_policy_name(dataset, stanford_cars_split_policy),
        "split_seed": (
            split_seed
            if dataset == "stanford_cars"
            and stanford_cars_split_policy == "internal_stratified_train"
            else None
        ),
        "official_test_labels": _has_official_test_labels(dataset, stanford_cars_split_policy),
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
        "calibration_status": "not_applicable_analytic_ridge_classifier",
        "batch_size": batch_size,
        "device": device,
    }


def run_finegrained_ranpac(
    *,
    run_id: int,
    seed: int,
    dataset: str,
    root: Optional[Path],
    n_tasks: Optional[int],
    backbone: str,
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    stanford_cars_split_policy: str,
    split_seed: int,
    projection_dim: int,
    ridge: float,
    ridge_mode: str,
    activation: str,
    projection_scale: str,
    normalize_input: bool,
) -> dict:
    _seed_everything(seed)
    root = dataset_root(dataset) if root is None else Path(root)
    n_tasks = default_n_tasks(dataset) if n_tasks is None else n_tasks
    device = _resolve_device(device)
    normalized_order_seed = None if class_order == "sequential" else (
        0 if class_order_seed is None else class_order_seed
    )
    tasks = get_finegrained_tasks(
        dataset,
        root=root,
        n_tasks=n_tasks,
        class_order=class_order,
        class_order_seed=normalized_order_seed,
        stanford_cars_split_policy=stanford_cars_split_policy,
        split_seed=split_seed,
        label_mode="dense",
    )
    class_count_total = sum(len(task["class_ids"]) for task in tasks)
    model = _load_sgfr_cifar100_backbone(backbone, device)
    classifier = RanPACClassifier(
        input_dim=_backbone_feature_dim(backbone),
        class_count_total=class_count_total,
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
    task_names = []
    task_class_ids = []
    task_raw_class_ids = []
    task_train_counts = {}
    task_test_counts = {}
    ridge_per_task: dict[str, float] = {}

    t0 = time.time()
    for j, task in enumerate(tasks):
        name = f"task_{j:02d}"
        task_names.append(name)
        class_ids = [int(class_id) for class_id in task["class_ids"]]
        task_class_ids.append(class_ids)
        task_raw_class_ids.append([int(class_id) for class_id in task.get("raw_class_ids", class_ids)])
        task_train_counts[name] = len(task["train_ds"])
        task_test_counts[name] = len(task["test_ds"])

        train_feats, train_labels = _extract_features_c100(
            model,
            task["train_ds"],
            device,
            batch_size,
        )
        classifier.update(train_feats, train_labels)
        ridge_per_task[name] = round(float(classifier.current_ridge), 8)

        test_cache[j] = _extract_features_c100(
            model,
            task["test_ds"],
            device,
            batch_size,
        )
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
    return {
        "method": f"ranpac_{dataset}",
        "dataset": dataset,
        "run_id": run_id,
        "seed": seed,
        "dataset_root": str(root),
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
        "classifier_mb": round(classifier.classifier_mb, 3),
        "calibration_status": "not_applicable_analytic_ridge_classifier",
        "D": None,
        "D_all_tasks": None,
        "BWT_cal": None,
        "net_crossing": None,
        "n_tasks": len(tasks),
        "class_order": class_order,
        "class_order_seed": normalized_order_seed,
        "split_policy": _split_policy_name(dataset, stanford_cars_split_policy),
        "split_seed": (
            split_seed
            if dataset == "stanford_cars"
            and stanford_cars_split_policy == "internal_stratified_train"
            else None
        ),
        "official_test_labels": _has_official_test_labels(dataset, stanford_cars_split_policy),
        "task_names": task_names,
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_raw_class_ids,
        "task_train_counts": task_train_counts,
        "task_test_counts": task_test_counts,
        "masked_diagonal": masked_diagonal,
        "diagonal_gap": diagonal_gap,
        "mean_diagonal_gap": round(float(np.mean(list(diagonal_gap.values()))), 3),
        "R_matrix": r_matrix,
        "elapsed_s": round(time.time() - t0, 1),
        **summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RanPAC on fine-grained frozen-feature Class-IL tasks")
    parser.add_argument("--dataset", required=True, choices=["cub200", "stanford_cars"])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--n-tasks", type=int, default=None)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--backbone", default="convnext_tiny", choices=list(SUPPORTED_BACKBONES))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--class-order", default="sequential", choices=["sequential", "shuffled"])
    parser.add_argument("--class-order-seed", type=int, default=0)
    parser.add_argument(
        "--stanford-cars-split-policy",
        default="official_class_folders",
        choices=[
            "official_class_folders",
            "internal_stratified_train",
            "official_train_test",
        ],
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--projection-dim", type=int, default=4096)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--ridge-mode", default="fixed", choices=["fixed", "auto"])
    parser.add_argument("--activation", default="relu", choices=["relu", "none"])
    parser.add_argument("--projection-scale", default="sqrt_dim", choices=["sqrt_dim", "source"])
    parser.add_argument("--normalize-input", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--save-path", type=Path, default=None)
    args = parser.parse_args()

    if args.runs <= 0:
        parser.error("--runs must be positive")
    if args.projection_dim < 0:
        parser.error("--projection-dim must be non-negative")
    if args.ridge < 0:
        parser.error("--ridge must be non-negative")

    device = _resolve_device(args.device)
    save_dir = args.save_dir
    summary_path = args.save_path
    if save_dir is None:
        if summary_path is not None:
            save_dir = summary_path.parent
        else:
            save_dir = (
                ROOT
                / "reports"
                / "runs"
                / f"ranpac_{args.dataset}_{args.backbone}_p{args.projection_dim}"
            )
    if summary_path is None:
        summary_path = (
            save_dir
            / f"ranpac_{args.dataset}_{args.backbone}_p{args.projection_dim}_results.json"
        )
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        protocol_config = make_finegrained_ranpac_protocol(
            dataset=args.dataset,
            root=args.root,
            n_tasks=args.n_tasks,
            backbone=args.backbone,
            batch_size=args.batch_size,
            device=device,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            stanford_cars_split_policy=args.stanford_cars_split_policy,
            split_seed=args.split_seed,
            projection_dim=args.projection_dim,
            ridge=args.ridge,
            ridge_mode=args.ridge_mode,
            activation=args.activation,
            projection_scale=args.projection_scale,
            normalize_input=args.normalize_input,
        )
        protocol = attach_fingerprints(protocol_config)
    except ValueError as exc:
        parser.error(str(exc))

    seeds = [42 + i * 7 for i in range(args.runs)]
    all_results = []

    print("=" * 70)
    print(f"RanPAC {args.dataset}: {args.runs} runs")
    print(
        f"  backbone={args.backbone}  projection_dim={args.projection_dim}  "
        f"ridge={args.ridge:g}  ridge_mode={args.ridge_mode}  device={device}"
    )
    print(f"  n_tasks={protocol_config['n_tasks']}  class_order={protocol_config['class_order']}")
    print(f"  split_policy={protocol_config['split_policy']}")
    print(f"  save -> {save_dir}")
    print("=" * 70)

    for run_id, seed in enumerate(seeds, start=1):
        out_path = save_dir / f"run_{run_id:02d}_result.json"
        if args.resume and out_path.exists():
            print(f"\n[Skip] Run {run_id} already complete")
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            require_matching_protocol(
                existing,
                protocol["protocol_fingerprint"],
                context=str(out_path),
            )
            all_results.append(existing)
            continue

        print(f'\n{"="*70}\nRUN {run_id}/{args.runs}  seed={seed}\n{"="*70}')
        result = run_finegrained_ranpac(
            run_id=run_id,
            seed=seed,
            dataset=args.dataset,
            root=args.root,
            n_tasks=args.n_tasks,
            backbone=args.backbone,
            batch_size=args.batch_size,
            device=device,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            stanford_cars_split_policy=args.stanford_cars_split_policy,
            split_seed=args.split_seed,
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
        print(f"  saved: {out_path}")

    avg_accs = [float(r["avg_acc"]) for r in all_results]
    bwts = [float(r["bwt"]) for r in all_results]
    fms = [float(r["avg_forgetting"]) for r in all_results]
    gaps = [float(r["mean_diagonal_gap"]) for r in all_results]
    summary = {
        "method": f"ranpac_{args.dataset}",
        "runs": args.runs,
        "avg_acc": _mean_std(avg_accs),
        "bwt": _mean_std(bwts),
        "fm": _mean_std(fms),
        "mean_diagonal_gap": _mean_std(gaps),
        "D": None,
        "D_all_tasks": None,
        "BWT_cal": None,
        "net_crossing": None,
        "calibration_status": "not_applicable_analytic_ridge_classifier",
        **protocol,
        "all_results": all_results,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nSummary")
    print(
        f"  avg_acc={summary['avg_acc']['mean']:.2f} +/- {summary['avg_acc']['std']:.2f}%  "
        f"bwt={summary['bwt']['mean']:+.2f} +/- {summary['bwt']['std']:.2f}%  "
        f"fm={summary['fm']['mean']:.2f} +/- {summary['fm']['std']:.2f}%  "
        f"gap={summary['mean_diagonal_gap']['mean']:.2f} +/- "
        f"{summary['mean_diagonal_gap']['std']:.2f} pp"
    )
    print(f"  saved: {summary_path}")


if __name__ == "__main__":
    main()
