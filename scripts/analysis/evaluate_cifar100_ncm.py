"""Evaluate frozen-feature NCM on Seq-CIFAR-100 Class-IL tasks."""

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

from src.data.cifar100_cil import (  # noqa: E402
    CIFAR100_ROOT,
    CIFAR100TaskDataset,
    N_CLASSES,
    TEST_TF,
    get_cifar100_tasks,
    make_cifar100_class_splits,
    make_cifar100_dense_label_map,
)
from src.evaluators.frozen_feature_ncm import (  # noqa: E402
    compute_ncm_prototypes,
    evaluate_ncm_features,
    summarize_r_matrix,
)
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol  # noqa: E402

SUPPORTED_BACKBONES = ("convnext_tiny", "resnet18", "resnet34", "resnet50", "swin_t")
_BACKBONE_FEATURE_DIMS = {
    "convnext_tiny": 768,
    "resnet18": 512,
    "resnet34": 512,
    "resnet50": 2048,
    "swin_t": 768,
}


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


def _backbone_feature_dim(backbone: str) -> int:
    try:
        return _BACKBONE_FEATURE_DIMS[backbone]
    except KeyError as exc:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}") from exc


def _load_cifar100_ncm_backbone(backbone: str, device: str) -> object:
    if backbone == "convnext_tiny":
        from src.trainers.fecam_leafnet_trainer import _load_backbone

        model = _load_backbone(device, imagenet_only=True)
        model.backbone_name = "convnext_tiny"
        model.feature_dim = int(model.model.classifier.in_features)
        model.pretraining = "imagenet1k"
        return model
    if backbone in ("resnet18", "resnet34", "resnet50", "swin_t"):
        from src.models.frozen_backbone import build_torchvision_backbone

        return build_torchvision_backbone(
            backbone,
            num_classes=1,
            pretrained=True,
        ).to(device)
    raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")


@torch.no_grad()
def _extract_features(
    model: object,
    dataset,
    device: str,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    feats, labels = [], []
    for imgs, lbls in loader:
        imgs = imgs.to(device)
        if hasattr(model, "extract_features"):
            if device == "xpu":
                with torch.amp.autocast("xpu", enabled=True, dtype=torch.bfloat16):
                    batch_feats = model.extract_features(imgs)
            else:
                batch_feats = model.extract_features(imgs)
        else:
            if device == "xpu":
                with torch.amp.autocast("xpu", enabled=True, dtype=torch.bfloat16):
                    out = model.model.convnext(pixel_values=imgs)
            else:
                out = model.model.convnext(pixel_values=imgs)
            batch_feats = out.pooler_output
        feats.append(batch_feats.float().cpu())
        labels.append(lbls.cpu())
    return torch.cat(feats), torch.cat(labels)


def _prototype_dataset(dataset: CIFAR100TaskDataset, prototype_transform: str) -> CIFAR100TaskDataset:
    if prototype_transform == "train":
        return dataset
    if prototype_transform != "eval":
        raise ValueError("prototype_transform must be one of: train, eval")
    return CIFAR100TaskDataset(dataset.images, dataset.labels, TEST_TF)


def make_cifar100_ncm_protocol(
    *,
    backbone: str,
    metric: str,
    n_tasks: int,
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    prototype_transform: str,
) -> dict:
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")
    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be one of: cosine, euclidean")
    if prototype_transform not in ("train", "eval"):
        raise ValueError("prototype_transform must be one of: train, eval")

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
        "method": "frozen_feature_ncm_cifar100",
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
        "classifier": "nearest_class_mean",
        "metric": metric,
        "prototype_source": "current_task_train_full",
        "prototype_memory": "one_mean_vector_per_seen_class",
        "prototype_transform": prototype_transform,
        "batch_size": batch_size,
        "device": device,
    }


def run_cifar100_ncm(
    *,
    run_id: int,
    seed: int,
    backbone: str,
    metric: str,
    n_tasks: int,
    batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    prototype_transform: str,
) -> dict:
    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric must be one of: cosine, euclidean")
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")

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

    prototypes: Dict[int, torch.Tensor] = {}
    test_cache: Dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    r_matrix: list[list[Optional[float]]] = [[None] * len(tasks) for _ in tasks]
    masked_diagonal: Dict[str, float] = {}
    diagonal_gap: Dict[str, float] = {}
    task_train_counts: Dict[str, int] = {}
    task_test_counts: Dict[str, int] = {}
    task_names: list[str] = []
    task_class_ids: list[list[int]] = []
    task_raw_class_ids: list[list[int]] = []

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

        proto_ds = _prototype_dataset(task["train_ds"], prototype_transform)
        train_feats, train_labels = _extract_features(
            model,
            proto_ds,
            device,
            batch_size,
        )
        prototypes.update(
            compute_ncm_prototypes(
                train_feats,
                train_labels,
                class_ids,
                metric=metric,
            )
        )
        del train_feats, train_labels

        test_cache[j] = _extract_features(
            model,
            task["test_ds"],
            device,
            batch_size,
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
            f"global={r_matrix[j][j]:.2f}%  "
            f"masked={masked_diagonal[name]:.2f}%  "
            f"gap={diagonal_gap[name]:.2f} pp  "
            f"prototypes={len(prototypes)}"
        )

    summary = summarize_r_matrix(r_matrix)
    gap_vals = list(diagonal_gap.values())
    return {
        "method": "frozen_feature_ncm_cifar100",
        "run_id": run_id,
        "seed": seed,
        "dataset": "cifar100",
        "dataset_root": str(CIFAR100_ROOT),
        "backbone": backbone,
        "pretraining": "imagenet1k",
        "feature_extractor": "frozen",
        "classifier": "nearest_class_mean",
        "metric": metric,
        "prototype_source": "current_task_train_full",
        "prototype_memory": "one_mean_vector_per_seen_class",
        "prototype_transform": prototype_transform,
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
        "mean_diagonal_gap": round(sum(gap_vals) / len(gap_vals), 5) if gap_vals else 0.0,
        "R_matrix": r_matrix,
        "elapsed_s": round(time.time() - t0, 1),
        **summary,
    }


def _summary_stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1) if len(values) > 1 else 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--backbone", default="convnext_tiny", choices=list(SUPPORTED_BACKBONES))
    parser.add_argument("--metric", default="cosine", choices=["cosine", "euclidean"])
    parser.add_argument("--n-tasks", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--class-order", default="sequential", choices=["sequential", "shuffled"])
    parser.add_argument("--class-order-seed", type=int, default=0)
    parser.add_argument("--prototype-transform", default="eval", choices=["train", "eval"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.runs <= 0:
        parser.error("--runs must be positive")

    device = _resolve_device(args.device)
    try:
        protocol_fields = attach_fingerprints(
            make_cifar100_ncm_protocol(
                backbone=args.backbone,
                metric=args.metric,
                n_tasks=args.n_tasks,
                batch_size=args.batch_size,
                device=device,
                class_order=args.class_order,
                class_order_seed=args.class_order_seed,
                prototype_transform=args.prototype_transform,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    sfx_parts = [args.backbone, args.metric, f"proto{args.prototype_transform}"]
    if args.class_order == "shuffled":
        sfx_parts.append(f"order{args.class_order_seed}")
    exp_sfx = "_".join(sfx_parts)
    save_dir = (
        args.save_dir
        if args.save_dir is not None
        else ROOT / "reports" / "runs" / f"ncm_cifar100_{exp_sfx}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print("Frozen-feature NCM Seq-CIFAR-100")
    print(
        f"  config      runs={args.runs}  device={device}  "
        f"backbone={args.backbone}  metric={args.metric}  "
        f"prototype_transform={args.prototype_transform}"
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
        result = run_cifar100_ncm(
            run_id=run_id,
            seed=seed,
            backbone=args.backbone,
            metric=args.metric,
            n_tasks=args.n_tasks,
            batch_size=args.batch_size,
            device=device,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            prototype_transform=args.prototype_transform,
        )
        result.update(protocol_fields)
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
        "method": f"ncm_cifar100_{exp_sfx}",
        "runs": args.runs,
        **protocol_fields,
        "avg_acc": _summary_stats(avg_accs),
        "bwt": _summary_stats(bwts),
        "fm": _summary_stats(fms),
        "mean_diagonal_gap": _summary_stats(gaps),
        "all_results": all_results,
    }
    summary_path = save_dir / f"ncm_cifar100_{exp_sfx}_results.json"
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
