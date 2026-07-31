"""Command-line launcher for FeCAM on fine-grained Class-IL tasks."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from src.data.finegrained_cil import default_n_tasks, dataset_root, get_finegrained_tasks
from src.evaluators.frozen_feature_ncm import summarize_r_matrix
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol
from src.trainers.fecam_cifar100_trainer import _extract_features_c100
from src.trainers.fecam_leafnet_trainer import FEAT_DIM, FeCAMClassifier, _load_backbone


def _resolve_device(device: str) -> str:
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)


def _stats(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)) if values else 0.0,
        "std": float(np.std(values, ddof=1) if len(values) > 1 else 0.0),
    }


def _split_policy_name(dataset: str, stanford_cars_split_policy: str) -> str:
    if dataset == "cub200":
        return "official_train_test_split"
    if stanford_cars_split_policy == "official_train_test":
        return "official_train_test_split"
    if stanford_cars_split_policy == "official_class_folders":
        return "official_class_folders"
    return "internal_stratified_train0.70"


def _has_official_test_labels(dataset: str, stanford_cars_split_policy: str) -> bool:
    return dataset == "cub200" or (
        dataset == "stanford_cars"
        and stanford_cars_split_policy in ("official_train_test", "official_class_folders")
    )


def _evaluate_features(
    classifier: FeCAMClassifier,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    allowed_class_ids: Optional[list[int]] = None,
) -> float:
    if features.numel() == 0:
        return 0.0
    preds = classifier.predict(features, allowed_class_ids=allowed_class_ids)
    return 100.0 * (preds == labels).float().mean().item()


def make_fecam_finegrained_protocol(
    *,
    dataset: str,
    root: Optional[Path],
    n_tasks: Optional[int],
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    stanford_cars_split_policy: str,
    split_seed: int,
    lambda_tukey: float,
    gamma1: float,
    gamma2: float,
) -> dict:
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
        "method": f"fecam_{dataset}",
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
        "backbone": "convnext_tiny",
        "pretraining": "imagenet1k",
        "feature_dim": FEAT_DIM,
        "feature_extractor": "frozen",
        "classifier": "fecam_mahalanobis_ncm",
        "lambda_tukey": lambda_tukey,
        "gamma1": gamma1,
        "gamma2": gamma2,
        "batch_size": batch_size,
        "device": device,
        "calibrate_diagonal": False,
        "calibration_status": "not_applicable_non_linear_mahalanobis_ncm",
    }


def run_fecam_finegrained(
    *,
    run_id: int,
    seed: int,
    dataset: str,
    root: Optional[Path],
    n_tasks: Optional[int],
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    stanford_cars_split_policy: str,
    split_seed: int,
    lambda_tukey: float,
    gamma1: float,
    gamma2: float,
) -> dict:
    _seed_everything(seed)
    device = _resolve_device(device)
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

    model = _load_backbone(device, imagenet_only=True)
    classifier = FeCAMClassifier(
        feat_dim=FEAT_DIM,
        lambda_tukey=lambda_tukey,
        gamma1=gamma1,
        gamma2=gamma2,
    )

    r_matrix: list[list[Optional[float]]] = [[None] * len(tasks) for _ in tasks]
    test_cache: Dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    task_names: list[str] = []
    task_class_ids_seen: list[list[int]] = []
    task_raw_class_ids_seen: list[list[int]] = []
    task_class_names: list[list[str]] = []
    task_train_counts: Dict[str, int] = {}
    task_test_counts: Dict[str, int] = {}
    masked_diagonal: Dict[str, float] = {}
    diagonal_gap: Dict[str, float] = {}

    t0 = time.time()
    for j, task in enumerate(tasks):
        name = f"task_{j:02d}"
        class_ids = [int(class_id) for class_id in task["class_ids"]]
        raw_class_ids = [int(class_id) for class_id in task.get("raw_class_ids", class_ids)]
        task_names.append(name)
        task_class_ids_seen.append(class_ids)
        task_raw_class_ids_seen.append(raw_class_ids)
        task_class_names.append([str(class_name) for class_name in task["class_names"]])
        task_train_counts[name] = len(task["train_ds"])
        task_test_counts[name] = len(task["test_ds"])

        train_feats, train_labels = _extract_features_c100(
            model,
            task["train_ds"],
            device,
            batch_size,
        )
        for class_id in class_ids:
            mask = train_labels == class_id
            if mask.sum().item() < 2:
                print(f"  [WARN] class {class_id} has only {mask.sum().item()} samples; skip")
                continue
            classifier.fit_class(class_id, train_feats[mask])
        del train_feats, train_labels

        test_cache[j] = _extract_features_c100(
            model,
            task["test_ds"],
            device,
            batch_size,
        )
        feats_j, labels_j = test_cache[j]
        masked_diagonal[name] = round(
            _evaluate_features(
                classifier,
                feats_j,
                labels_j,
                allowed_class_ids=class_ids,
            ),
            3,
        )
        for i in range(j + 1):
            feats_i, labels_i = test_cache[i]
            r_matrix[i][j] = round(
                _evaluate_features(classifier, feats_i, labels_i),
                3,
            )
        diagonal_gap[name] = round(masked_diagonal[name] - float(r_matrix[j][j]), 3)
        print(
            f"task {j + 1:02d}/{len(tasks):02d}  "
            f"global={r_matrix[j][j]:.2f}%  "
            f"masked={masked_diagonal[name]:.2f}%  "
            f"gap={diagonal_gap[name]:.2f} pp  classes={len(classifier.prototypes)}"
        )

    summary = summarize_r_matrix(r_matrix)
    gap_vals = list(diagonal_gap.values())
    n_classes = len(classifier.prototypes)
    classifier_mb = (n_classes * FEAT_DIM * 4 + n_classes * FEAT_DIM * FEAT_DIM * 4) / 1e6
    elapsed = time.time() - t0
    return {
        "method": f"fecam_{dataset}",
        "dataset": dataset,
        "run_id": run_id,
        "seed": seed,
        "dataset_root": str(root),
        "backbone": "convnext_tiny",
        "pretraining": "imagenet1k",
        "feature_extractor": "frozen",
        "classifier": "fecam_mahalanobis_ncm",
        "n_tasks": len(tasks),
        "device": device,
        "lambda_tukey": lambda_tukey,
        "gamma1": gamma1,
        "gamma2": gamma2,
        "elapsed_s": round(elapsed, 1),
        "masked_diagonal": masked_diagonal,
        "diagonal_gap": diagonal_gap,
        "mean_diagonal_gap": round(float(np.mean(gap_vals)), 5) if gap_vals else 0.0,
        "D": None,
        "BWT_cal": None,
        "net_crossing": None,
        "calibration_status": "not_applicable_non_linear_mahalanobis_ncm",
        "task_names": task_names,
        "task_class_ids": task_class_ids_seen,
        "task_raw_class_ids": task_raw_class_ids_seen,
        "task_class_names": task_class_names,
        "task_train_counts": task_train_counts,
        "task_test_counts": task_test_counts,
        "num_classes": n_classes,
        "classifier_mb": round(classifier_mb, 2),
        "R_matrix": r_matrix,
        **summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FeCAM on fine-grained Class-IL tasks")
    parser.add_argument("--dataset", required=True, choices=["cub200", "stanford_cars"])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--n-tasks", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="xpu")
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
    parser.add_argument("--lambda-tukey", type=float, default=0.5)
    parser.add_argument("--gamma1", type=float, default=1.0)
    parser.add_argument("--gamma2", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.runs <= 0:
        parser.error("--runs must be positive")

    device = _resolve_device(args.device)
    protocol_config = make_fecam_finegrained_protocol(
        dataset=args.dataset,
        root=args.root,
        n_tasks=args.n_tasks,
        batch_size=args.batch_size,
        device=device,
        class_order=args.class_order,
        class_order_seed=args.class_order_seed,
        stanford_cars_split_policy=args.stanford_cars_split_policy,
        split_seed=args.split_seed,
        lambda_tukey=args.lambda_tukey,
        gamma1=args.gamma1,
        gamma2=args.gamma2,
    )
    protocol = attach_fingerprints(protocol_config)
    save_dir = (
        args.save_dir
        if args.save_dir is not None
        else ROOT / "reports" / "runs" / f"fecam_{args.dataset}_convnext_tiny"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"FeCAM {args.dataset}: {args.runs} runs")
    print(
        f"  device={device}  lambda_tukey={args.lambda_tukey:g}  "
        f"gamma1={args.gamma1:g}  gamma2={args.gamma2:g}"
    )
    print(f"  split_policy={protocol_config['split_policy']}  save -> {save_dir}")
    print("=" * 70)

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]
    for run_id, seed in enumerate(seeds, start=1):
        out_path = save_dir / f"run_{run_id:02d}_result.json"
        if args.resume and out_path.exists():
            print(f"\n[Skip] Run {run_id} already complete")
            with open(out_path, encoding="utf-8") as f:
                existing = json.load(f)
            require_matching_protocol(
                existing,
                protocol["protocol_fingerprint"],
                context=str(out_path),
            )
            all_results.append(existing)
            continue

        print(f'\n{"="*70}\nRUN {run_id}/{args.runs}  seed={seed}\n{"="*70}')
        t_run = time.time()
        result = run_fecam_finegrained(
            run_id=run_id,
            seed=seed,
            dataset=args.dataset,
            root=args.root,
            n_tasks=args.n_tasks,
            batch_size=args.batch_size,
            device=device,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            stanford_cars_split_policy=args.stanford_cars_split_policy,
            split_seed=args.split_seed,
            lambda_tukey=args.lambda_tukey,
            gamma1=args.gamma1,
            gamma2=args.gamma2,
        )
        result.update(attach_fingerprints(protocol_config, run_id=run_id, seed=seed))
        all_results.append(result)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}  ({(time.time() - t_run) / 60:.1f} min)")

    avg_accs = [float(r["avg_acc"]) for r in all_results]
    bwts = [float(r["bwt"]) for r in all_results]
    fms = [float(r["avg_forgetting"]) for r in all_results]
    gaps = [float(r.get("mean_diagonal_gap", 0.0)) for r in all_results]
    classifier_mbs = [float(r.get("classifier_mb", 0.0)) for r in all_results]

    print(f'\n{"="*70}\nSUMMARY: {args.runs} runs\n{"="*70}')
    print(
        f"  Avg Acc: {np.mean(avg_accs):.2f} +/- "
        f"{np.std(avg_accs, ddof=1) if len(avg_accs) > 1 else 0.0:.2f}%"
    )
    print(
        f"  BWT:     {np.mean(bwts):+.2f} +/- "
        f"{np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0:.2f}%"
    )
    print(
        f"  FM:      {np.mean(fms):.2f} +/- "
        f"{np.std(fms, ddof=1) if len(fms) > 1 else 0.0:.2f}%"
    )
    print(
        f"  Gap:     {np.mean(gaps):.2f} +/- "
        f"{np.std(gaps, ddof=1) if len(gaps) > 1 else 0.0:.2f} pp"
    )

    summary = {
        "method": f"fecam_{args.dataset}",
        "runs": args.runs,
        **protocol,
        "avg_acc": _stats(avg_accs),
        "bwt": _stats(bwts),
        "fm": _stats(fms),
        "mean_diagonal_gap": _stats(gaps),
        "D": None,
        "BWT_cal": None,
        "net_crossing": None,
        "calibration_status": "not_applicable_non_linear_mahalanobis_ncm",
        "classifier_mb": _stats(classifier_mbs),
        "all_results": all_results,
    }
    summary_path = save_dir / f"fecam_{args.dataset}_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Summary -> {summary_path}")


if __name__ == "__main__":
    main()
