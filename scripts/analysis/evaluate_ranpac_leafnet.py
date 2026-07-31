"""Evaluate RanPAC on LeafNet frozen-feature Class-IL tasks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from scripts.analysis.evaluate_leafnet_ncm import (  # noqa: E402
    FEAT_DIM,
    LEAFNET_ROOT,
    _build_leafnet_tasks,
    _extract_features,
    _load_backbone,
    _mean_std,
    _resolve_device,
    _seed_everything,
)
from src.evaluators.frozen_feature_ncm import summarize_r_matrix  # noqa: E402
from src.evaluators.ranpac import RanPACClassifier  # noqa: E402
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol  # noqa: E402


def make_leafnet_ranpac_protocol(
    *,
    batch_size: int,
    device: str,
    pretraining: str,
    projection_dim: int,
    ridge: float,
    ridge_mode: str,
    activation: str,
    projection_scale: str,
    normalize_input: bool,
) -> dict:
    if pretraining not in ("imagenet1k", "tomato_stage1"):
        raise ValueError("pretraining must be one of: imagenet1k, tomato_stage1")

    tasks, class_count_total = _build_leafnet_tasks(seed=42)
    task_names = [task["name"] for task in tasks]
    task_class_ids = [
        [int(class_id) for class_id in task["class_ids"]]
        for task in tasks
    ]
    task_class_names = [task["class_names"] for task in tasks]
    return {
        "method": "ranpac_leafnet",
        "dataset": "leafnet",
        "dataset_root": str(LEAFNET_ROOT),
        "task_order": "tomato_then_leafnet_tasks",
        "n_tasks": len(tasks),
        "class_count_total": class_count_total,
        "task_names": task_names,
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_class_ids,
        "task_class_names": task_class_names,
        "label_mode": "dense_incremental_by_task_order",
        "backbone": "convnext_tiny",
        "pretraining": pretraining,
        "feature_dim": FEAT_DIM,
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


def run_leafnet_ranpac(
    *,
    run_id: int,
    seed: int,
    batch_size: int,
    device: str,
    pretraining: str,
    projection_dim: int,
    ridge: float,
    ridge_mode: str,
    activation: str,
    projection_scale: str,
    normalize_input: bool,
) -> dict:
    if pretraining not in ("imagenet1k", "tomato_stage1"):
        raise ValueError("pretraining must be one of: imagenet1k, tomato_stage1")

    _seed_everything(seed)
    device = _resolve_device(device)
    tasks, class_count_total = _build_leafnet_tasks(seed=seed)
    model = _load_backbone(device, imagenet_only=(pretraining == "imagenet1k"))
    classifier = RanPACClassifier(
        input_dim=FEAT_DIM,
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
    r_matrix: list[list[float | None]] = [[None] * len(tasks) for _ in tasks]
    masked_diagonal: dict[str, float] = {}
    diagonal_gap: dict[str, float] = {}
    task_train_counts: dict[str, int] = {}
    task_test_counts: dict[str, int] = {}
    ridge_per_task: dict[str, float] = {}

    t0 = time.time()
    for j, task in enumerate(tasks):
        name = task["name"]
        class_ids = [int(class_id) for class_id in task["class_ids"]]
        task_train_counts[name] = len(task["train_samples"])
        task_test_counts[name] = len(task["test_samples"])

        train_feats, train_labels = _extract_features(
            model,
            task["train_samples"],
            device,
            batch_size=batch_size,
        )
        classifier.update(train_feats, train_labels)
        ridge_per_task[name] = round(float(classifier.current_ridge), 8)

        test_cache[j] = _extract_features(
            model,
            task["test_samples"],
            device,
            batch_size=batch_size,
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
            f"{name:16s}  global={r_matrix[j][j]:.2f}%  "
            f"masked={masked_diagonal[name]:.2f}%  "
            f"gap={diagonal_gap[name]:.2f} pp  "
            f"ridge={classifier.current_ridge:.2g}  "
            f"seen={len(classifier.seen_classes)}"
        )

    summary = summarize_r_matrix(r_matrix)
    task_names = [task["name"] for task in tasks]
    task_class_ids = [
        [int(class_id) for class_id in task["class_ids"]]
        for task in tasks
    ]
    task_class_names = [task["class_names"] for task in tasks]
    return {
        "method": "ranpac_leafnet",
        "dataset": "leafnet",
        "run_id": run_id,
        "seed": seed,
        "dataset_root": str(LEAFNET_ROOT),
        "backbone": "convnext_tiny",
        "pretraining": pretraining,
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
        "class_count_total": class_count_total,
        "task_names": task_names,
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_class_ids,
        "task_class_names": task_class_names,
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
    parser = argparse.ArgumentParser(description="RanPAC on LeafNet frozen-feature Class-IL")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--backbone", default="convnext_tiny", choices=["convnext_tiny"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="xpu")
    parser.add_argument(
        "--pretraining",
        default="imagenet1k",
        choices=["imagenet1k", "tomato_stage1"],
    )
    parser.add_argument("--imagenet-only", action="store_true")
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
    if args.imagenet_only:
        args.pretraining = "imagenet1k"

    device = _resolve_device(args.device)
    save_dir = (
        args.save_dir
        if args.save_dir is not None
        else ROOT / "reports" / "runs" / f"ranpac_leafnet_{args.backbone}_p{args.projection_dim}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    try:
        protocol_config = make_leafnet_ranpac_protocol(
            batch_size=args.batch_size,
            device=device,
            pretraining=args.pretraining,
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
    print(f"RanPAC LeafNet: {args.runs} runs")
    print(
        f"  backbone={args.backbone}  projection_dim={args.projection_dim}  "
        f"ridge={args.ridge:g}  ridge_mode={args.ridge_mode}  device={device}"
    )
    print(f"  pretraining={args.pretraining}")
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
        result = run_leafnet_ranpac(
            run_id=run_id,
            seed=seed,
            batch_size=args.batch_size,
            device=device,
            pretraining=args.pretraining,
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
        "method": "ranpac_leafnet",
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
    summary_path = save_dir / f"ranpac_leafnet_{args.backbone}_p{args.projection_dim}_results.json"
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
