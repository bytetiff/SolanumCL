"""Evaluate an offline linear probe on frozen fine-grained image features."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from src.data.finegrained_cil import (  # noqa: E402
    FineGrainedTaskDataset,
    TEST_TF,
    DATASET_TOTAL_CLASSES,
    default_n_tasks,
    dataset_root,
    get_finegrained_tasks,
)
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol  # noqa: E402
from src.trainers.fecam_cifar100_trainer import _extract_features_c100  # noqa: E402
from src.trainers.sgfr_cifar100_trainer import (  # noqa: E402
    SUPPORTED_BACKBONES,
    _load_sgfr_cifar100_backbone,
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


def _feature_dim_for_backbone(backbone: str) -> int:
    if backbone in ("convnext_tiny", "swin_t"):
        return 768
    if backbone in ("resnet18", "resnet34"):
        return 512
    if backbone == "resnet50":
        return 2048
    raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")


def _summary_stats(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": round(float(np.mean(values)), 5),
        "std": round(float(np.std(values, ddof=1) if len(values) > 1 else 0.0), 5),
    }


def _eval_transform_dataset(dataset: FineGrainedTaskDataset) -> FineGrainedTaskDataset:
    return FineGrainedTaskDataset(dataset.samples, TEST_TF)


def _concat_task_features(
    *,
    model: object,
    tasks: list[dict],
    split: str,
    train_feature_transform: str,
    device: str,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_features: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    for task in tasks:
        ds = task[f"{split}_ds"]
        if split == "train" and train_feature_transform == "eval":
            ds = _eval_transform_dataset(ds)
        features, labels = _extract_features_c100(model, ds, device, batch_size)
        all_features.append(features.float())
        all_labels.append(labels.long())
    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


def _accuracy(
    head: torch.nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    device: str,
    batch_size: int,
) -> float:
    head.eval()
    correct = 0
    total = 0
    loader = DataLoader(TensorDataset(features, labels), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for feats, lbls in loader:
            feats = feats.to(device)
            lbls = lbls.to(device)
            preds = head(feats).argmax(dim=1)
            correct += int((preds == lbls).sum().item())
            total += int(lbls.numel())
    return round(100.0 * correct / total, 5) if total else 0.0


def _train_linear_probe(
    *,
    seed: int,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    n_classes: int,
    feature_dim: int,
    device: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    train_batch_size: int,
    eval_batch_size: int,
) -> dict:
    _seed_everything(seed)
    head = torch.nn.Linear(feature_dim, n_classes).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=train_batch_size,
        shuffle=True,
        generator=generator,
    )

    t0 = time.time()
    final_loss = 0.0
    for _ in range(epochs):
        head.train()
        total_loss = 0.0
        total_seen = 0
        for feats, lbls in loader:
            feats = feats.to(device)
            lbls = lbls.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(feats), lbls)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(lbls.numel())
            total_seen += int(lbls.numel())
        final_loss = total_loss / max(total_seen, 1)

    train_acc = _accuracy(
        head,
        train_features,
        train_labels,
        device=device,
        batch_size=eval_batch_size,
    )
    test_acc = _accuracy(
        head,
        test_features,
        test_labels,
        device=device,
        batch_size=eval_batch_size,
    )
    return {
        "seed": seed,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "final_loss": round(final_loss, 6),
        "elapsed_s": round(time.time() - t0, 1),
    }


def _task_count_map(tasks: list[dict], split: str) -> dict[str, int]:
    return {
        f"task_{idx:02d}": len(task[f"{split}_ds"])
        for idx, task in enumerate(tasks)
    }


def make_linear_probe_protocol(
    *,
    dataset: str,
    root: Path,
    n_tasks: int,
    backbone: str,
    batch_size: int,
    train_batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    stanford_cars_split_policy: str,
    split_seed: int,
    train_feature_transform: str,
    runs: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    tasks: list[dict],
) -> dict:
    normalized_order_seed = None if class_order == "sequential" else class_order_seed
    task_class_ids = [
        [int(class_id) for class_id in task["class_ids"]]
        for task in tasks
    ]
    task_raw_class_ids = [
        [int(class_id) for class_id in task.get("raw_class_ids", task["class_ids"])]
        for task in tasks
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
        "method": "frozen_feature_offline_linear_probe",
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
        "class_order": class_order,
        "class_order_seed": normalized_order_seed,
        "n_tasks": n_tasks,
        "class_count_total": DATASET_TOTAL_CLASSES[dataset],
        "task_class_ids": task_class_ids,
        "task_raw_class_ids": task_raw_class_ids,
        "task_train_counts": _task_count_map(tasks, "train"),
        "task_test_counts": _task_count_map(tasks, "test"),
        "label_mode": "dense_by_task_order",
        "backbone": backbone,
        "pretraining": "imagenet1k",
        "feature_dim": _feature_dim_for_backbone(backbone),
        "feature_extractor": "frozen",
        "classifier": "offline_linear_head",
        "train_feature_transform": train_feature_transform,
        "test_feature_transform": "eval",
        "optimizer": "adamw",
        "runs": runs,
        "epochs": epochs,
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "train_batch_size": train_batch_size,
        "device": device,
    }


def run_finegrained_linear_probe(
    *,
    dataset: str,
    root: Optional[Path],
    n_tasks: Optional[int],
    backbone: str,
    batch_size: int,
    train_batch_size: int,
    device: str,
    class_order: str,
    class_order_seed: Optional[int],
    stanford_cars_split_policy: str,
    split_seed: int,
    train_feature_transform: str,
    runs: int,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> dict:
    if dataset not in ("cub200", "stanford_cars"):
        raise ValueError("dataset must be one of: cub200, stanford_cars")
    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"backbone must be one of: {', '.join(SUPPORTED_BACKBONES)}")
    if train_feature_transform not in ("train", "eval"):
        raise ValueError("train_feature_transform must be one of: train, eval")
    if runs <= 0:
        raise ValueError("runs must be positive")
    if epochs <= 0:
        raise ValueError("epochs must be positive")

    root = dataset_root(dataset) if root is None else Path(root)
    n_tasks = default_n_tasks(dataset) if n_tasks is None else n_tasks
    device = _resolve_device(device)
    normalized_order_seed = None if class_order == "sequential" else class_order_seed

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
    feature_dim = _feature_dim_for_backbone(backbone)
    n_classes = DATASET_TOTAL_CLASSES[dataset]

    model = _load_sgfr_cifar100_backbone(backbone, device)
    t0 = time.time()
    train_features, train_labels = _concat_task_features(
        model=model,
        tasks=tasks,
        split="train",
        train_feature_transform=train_feature_transform,
        device=device,
        batch_size=batch_size,
    )
    test_features, test_labels = _concat_task_features(
        model=model,
        tasks=tasks,
        split="test",
        train_feature_transform=train_feature_transform,
        device=device,
        batch_size=batch_size,
    )
    feature_elapsed_s = round(time.time() - t0, 1)
    del model

    all_results = []
    seeds = [42 + i * 7 for i in range(runs)]
    for run_id, seed in enumerate(seeds, 1):
        print(f"Run {run_id}/{runs}  seed={seed}")
        result = _train_linear_probe(
            seed=seed,
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            test_labels=test_labels,
            n_classes=n_classes,
            feature_dim=feature_dim,
            device=device,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            train_batch_size=train_batch_size,
            eval_batch_size=batch_size,
        )
        result["run_id"] = run_id
        all_results.append(result)
        print(
            f"  train={result['train_acc']:.2f}%  "
            f"test={result['test_acc']:.2f}%  "
            f"loss={result['final_loss']:.4f}"
        )

    protocol_config = make_linear_probe_protocol(
        dataset=dataset,
        root=root,
        n_tasks=n_tasks,
        backbone=backbone,
        batch_size=batch_size,
        train_batch_size=train_batch_size,
        device=device,
        class_order=class_order,
        class_order_seed=class_order_seed,
        stanford_cars_split_policy=stanford_cars_split_policy,
        split_seed=split_seed,
        train_feature_transform=train_feature_transform,
        runs=runs,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        tasks=tasks,
    )
    test_values = [float(item["test_acc"]) for item in all_results]
    train_values = [float(item["train_acc"]) for item in all_results]
    summary = {
        "method": "frozen_feature_offline_linear_probe",
        "dataset": dataset,
        "backbone": backbone,
        "runs": runs,
        "epochs": epochs,
        "train_feature_transform": train_feature_transform,
        "train_count": int(train_labels.numel()),
        "test_count": int(test_labels.numel()),
        "feature_extraction_elapsed_s": feature_elapsed_s,
        "test_acc": _summary_stats(test_values),
        "train_acc": _summary_stats(train_values),
        "best_test_acc": round(max(test_values), 5) if test_values else 0.0,
        "all_results": all_results,
    }
    summary.update(attach_fingerprints(protocol_config))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["cub200", "stanford_cars"])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--n-tasks", type=int, default=None)
    parser.add_argument("--backbone", default="convnext_tiny", choices=list(SUPPORTED_BACKBONES))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-batch-size", type=int, default=256)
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
    parser.add_argument("--train-feature-transform", default="eval", choices=["train", "eval"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-path", type=Path, default=None)
    args = parser.parse_args()

    save_path = args.save_path
    if save_path is None:
        save_path = (
            ROOT
            / "reports"
            / "runs"
            / f"linear_probe_{args.dataset}_{args.backbone}_e{args.epochs}"
            / "linear_probe_results.json"
        )
    if args.resume and save_path.exists():
        existing = json.loads(save_path.read_text(encoding="utf-8"))
        tasks = get_finegrained_tasks(
            args.dataset,
            root=dataset_root(args.dataset) if args.root is None else args.root,
            n_tasks=default_n_tasks(args.dataset) if args.n_tasks is None else args.n_tasks,
            class_order=args.class_order,
            class_order_seed=None if args.class_order == "sequential" else args.class_order_seed,
            stanford_cars_split_policy=args.stanford_cars_split_policy,
            split_seed=args.split_seed,
            label_mode="dense",
        )
        device = _resolve_device(args.device)
        protocol = attach_fingerprints(
            make_linear_probe_protocol(
                dataset=args.dataset,
                root=dataset_root(args.dataset) if args.root is None else args.root,
                n_tasks=default_n_tasks(args.dataset) if args.n_tasks is None else args.n_tasks,
                backbone=args.backbone,
                batch_size=args.batch_size,
                train_batch_size=args.train_batch_size,
                device=device,
                class_order=args.class_order,
                class_order_seed=args.class_order_seed,
                stanford_cars_split_policy=args.stanford_cars_split_policy,
                split_seed=args.split_seed,
                train_feature_transform=args.train_feature_transform,
                runs=args.runs,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                tasks=tasks,
            )
        )
        require_matching_protocol(
            existing,
            protocol["protocol_fingerprint"],
            context=str(save_path),
        )
        print(f"resume: using existing {save_path}")
        return

    result = run_finegrained_linear_probe(
        dataset=args.dataset,
        root=args.root,
        n_tasks=args.n_tasks,
        backbone=args.backbone,
        batch_size=args.batch_size,
        train_batch_size=args.train_batch_size,
        device=args.device,
        class_order=args.class_order,
        class_order_seed=args.class_order_seed,
        stanford_cars_split_policy=args.stanford_cars_split_policy,
        split_seed=args.split_seed,
        train_feature_transform=args.train_feature_transform,
        runs=args.runs,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary")
    print(
        f"  test_acc={result['test_acc']['mean']:.2f} +/- "
        f"{result['test_acc']['std']:.2f}%  "
        f"train_acc={result['train_acc']['mean']:.2f} +/- "
        f"{result['train_acc']['std']:.2f}%"
    )
    print(f"  saved: {save_path}")


if __name__ == "__main__":
    main()
