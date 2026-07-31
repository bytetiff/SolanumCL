"""Evaluate frozen-feature NCM on LeafNet Class-IL tasks."""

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

from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.evaluators.frozen_feature_ncm import (
    compute_ncm_prototypes,
    evaluate_ncm_features,
    summarize_r_matrix,
)
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol
from src.trainers.derpp_leafnet_trainer import FEAT_DIM, TOMATO_PREFIX
from src.trainers.fecam_leafnet_trainer import _extract_features, _load_backbone
from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_ROOT,
    LEAFNET_TASKS,
    _assign_labels,
    _scan_leafnet_prefix,
    _stratified_split,
)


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


def _mean_std(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "std": None}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _build_leafnet_tasks(seed: int) -> tuple[list[dict], int]:
    encoder = IncrementalLabelEncoder(normalize=False)
    tasks: list[dict] = []

    tomato_raw = _scan_leafnet_prefix(LEAFNET_ROOT, TOMATO_PREFIX)
    tomato_classes = sorted({cls for _path, cls in tomato_raw})
    encoder.fit_new(tomato_classes)
    tomato_data = _assign_labels(tomato_raw, encoder)
    tomato_train, _, tomato_test = _stratified_split(tomato_data, seed=seed)
    tasks.append(
        {
            "name": "Tomato",
            "class_ids": [int(encoder.class_to_idx[cls]) for cls in tomato_classes],
            "class_names": tomato_classes,
            "train_samples": tomato_train,
            "test_samples": tomato_test,
        }
    )

    for task_name, prefixes in LEAFNET_TASKS:
        raw = _scan_leafnet_prefix(LEAFNET_ROOT, prefixes)
        class_names = sorted({cls for _path, cls in raw})
        encoder.fit_new(class_names)
        data = _assign_labels(raw, encoder)
        train_samples, _, test_samples = _stratified_split(data, seed=seed)
        tasks.append(
            {
                "name": task_name,
                "class_ids": [int(encoder.class_to_idx[cls]) for cls in class_names],
                "class_names": class_names,
                "train_samples": train_samples,
                "test_samples": test_samples,
            }
        )

    return tasks, int(len(encoder.class_to_idx))


def make_leafnet_ncm_protocol(
    *,
    batch_size: int,
    device: str,
    metric: str,
    pretraining: str,
) -> dict:
    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be one of: cosine, euclidean")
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
        "method": "frozen_feature_ncm_leafnet",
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
        "classifier": "nearest_class_mean",
        "metric": metric,
        "prototype_source": "current_task_train_full",
        "prototype_memory": "one_mean_vector_per_seen_class",
        "batch_size": batch_size,
        "device": device,
    }


def run_leafnet_ncm(
    *,
    run_id: int,
    seed: int,
    batch_size: int,
    device: str,
    metric: str,
    pretraining: str,
) -> dict:
    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be one of: cosine, euclidean")
    if pretraining not in ("imagenet1k", "tomato_stage1"):
        raise ValueError("pretraining must be one of: imagenet1k, tomato_stage1")

    _seed_everything(seed)
    device = _resolve_device(device)
    tasks, class_count_total = _build_leafnet_tasks(seed=seed)
    model = _load_backbone(device, imagenet_only=(pretraining == "imagenet1k"))

    prototypes: Dict[int, torch.Tensor] = {}
    test_cache: Dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    r_matrix: list[list[Optional[float]]] = [[None] * len(tasks) for _ in tasks]
    masked_diagonal: Dict[str, float] = {}
    diagonal_gap: Dict[str, float] = {}
    task_train_counts: Dict[str, int] = {}
    task_test_counts: Dict[str, int] = {}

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
        prototypes.update(
            compute_ncm_prototypes(
                train_feats,
                train_labels,
                class_ids,
                metric=metric,
            )
        )
        test_cache[j] = _extract_features(
            model,
            task["test_samples"],
            device,
            batch_size=batch_size,
        )
        masked_diagonal[name] = round(
            evaluate_ncm_features(
                test_cache[j][0],
                test_cache[j][1],
                prototypes,
                metric=metric,
                allowed_class_ids=class_ids,
            ),
            3,
        )
        for i in range(j + 1):
            feats_i, labels_i = test_cache[i]
            r_matrix[i][j] = round(
                evaluate_ncm_features(
                    feats_i,
                    labels_i,
                    prototypes,
                    metric=metric,
                ),
                3,
            )
        diagonal_gap[name] = round(masked_diagonal[name] - float(r_matrix[j][j]), 3)
        print(
            f"task {j + 1:02d}/{len(tasks):02d}  "
            f"{name:16s}  global={r_matrix[j][j]:.2f}%  "
            f"masked={masked_diagonal[name]:.2f}%  prototypes={len(prototypes)}"
        )

    summary = summarize_r_matrix(r_matrix)
    task_names = [task["name"] for task in tasks]
    task_class_ids = [
        [int(class_id) for class_id in task["class_ids"]]
        for task in tasks
    ]
    task_class_names = [task["class_names"] for task in tasks]
    return {
        "method": "frozen_feature_ncm_leafnet",
        "dataset": "leafnet",
        "run_id": run_id,
        "seed": seed,
        "dataset_root": str(LEAFNET_ROOT),
        "backbone": "convnext_tiny",
        "pretraining": pretraining,
        "feature_extractor": "frozen",
        "classifier": "nearest_class_mean",
        "metric": metric,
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
    parser = argparse.ArgumentParser(description="Frozen-feature NCM on LeafNet Class-IL")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--backbone", default="convnext_tiny", choices=["convnext_tiny"])
    parser.add_argument("--metric", default="cosine", choices=["cosine", "euclidean"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="xpu")
    parser.add_argument(
        "--pretraining",
        default="imagenet1k",
        choices=["imagenet1k", "tomato_stage1"],
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    device = _resolve_device(args.device)
    save_dir = (
        args.save_dir
        if args.save_dir is not None
        else ROOT / "reports" / "runs" / f"ncm_leafnet_{args.backbone}_{args.metric}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    protocol_config = make_leafnet_ncm_protocol(
        batch_size=args.batch_size,
        device=device,
        metric=args.metric,
        pretraining=args.pretraining,
    )
    protocol = attach_fingerprints(protocol_config)
    seeds = [42 + i * 7 for i in range(args.runs)]
    all_results = []

    print("=" * 70)
    print(f"NCM LeafNet: {args.runs} runs")
    print(f"  backbone={args.backbone}  metric={args.metric}  device={device}")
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
        result = run_leafnet_ncm(
            run_id=run_id,
            seed=seed,
            batch_size=args.batch_size,
            device=device,
            metric=args.metric,
            pretraining=args.pretraining,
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
        "method": "frozen_feature_ncm_leafnet",
        "runs": args.runs,
        "avg_acc": _mean_std(avg_accs),
        "bwt": _mean_std(bwts),
        "fm": _mean_std(fms),
        "mean_diagonal_gap": _mean_std(gaps),
        **protocol,
        "all_results": all_results,
    }
    summary_path = save_dir / f"ncm_leafnet_{args.backbone}_{args.metric}_results.json"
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
