"""Command-line launcher for Experience Replay baselines."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import torch

from src.data.finegrained_cil import dataset_root, default_n_tasks
from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol
from src.trainers.er_trainer import (
    make_er_cifar100_protocol,
    make_er_finegrained_protocol,
    make_er_leafnet_protocol,
    run_er_cifar100,
    run_er_finegrained,
    run_er_leafnet,
)


def _mean_std(values):
    if not values:
        return {"mean": None, "std": None}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _float_token(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _available_device(requested: str) -> str:
    if requested == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested


def _default_save_dir(args: argparse.Namespace) -> Path:
    parts = [f"er_{args.dataset}"]
    if args.dataset == "stanford_cars" and args.stanford_cars_split_policy == "official_class_folders":
        parts.append("officialfolders")
    if args.dataset == "stanford_cars" and args.stanford_cars_split_policy == "internal_stratified_train":
        parts.append("internal")
    if args.dataset == "leafnet" and args.imagenet_only:
        parts.append("imgnet")
    if args.buffer_size != 5000:
        parts.append(f"buf{args.buffer_size}")
    if args.calibrate_diagonal:
        parts.append(f"rcal{args.calibration_steps}")
    if args.weight_alignment:
        parts.append("wa")
    if args.bias_correction:
        parts.append("bic")
    if args.post_task_head_alignment:
        if args.adaptive_head_alignment:
            parts.append(
                f"adapthalign{args.head_alignment_steps}_gap"
                f"{_float_token(args.head_alignment_gap_low)}-"
                f"{_float_token(args.head_alignment_gap_high)}"
            )
        else:
            parts.append(f"halign{args.head_alignment_steps}")
    return ROOT / "reports" / "runs" / "_".join(parts)


def _summary_name(args: argparse.Namespace) -> str:
    name = f"er_{args.dataset}"
    if args.weight_alignment:
        name += "_wa"
    if args.bias_correction:
        name += "_bic"
    if args.calibrate_diagonal:
        name += f"_rcal{args.calibration_steps}"
    if args.post_task_head_alignment:
        if args.adaptive_head_alignment:
            name += (
                f"_adapthalign{args.head_alignment_steps}"
                f"_gap{_float_token(args.head_alignment_gap_low)}-"
                f"{_float_token(args.head_alignment_gap_high)}"
            )
        else:
            name += f"_halign{args.head_alignment_steps}"
    return name


def _build_protocol(args: argparse.Namespace, device: str) -> dict:
    common = dict(
        buffer_size=args.buffer_size,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        calibrate_diagonal=args.calibrate_diagonal,
        calibration_steps=args.calibration_steps,
        calibration_lr=args.calibration_lr,
        post_task_head_alignment=args.post_task_head_alignment,
        head_alignment_steps=args.head_alignment_steps,
        head_alignment_lr=args.head_alignment_lr,
        adaptive_head_alignment=args.adaptive_head_alignment,
        head_alignment_gap_low=args.head_alignment_gap_low,
        head_alignment_gap_high=args.head_alignment_gap_high,
        weight_alignment=args.weight_alignment,
        bias_correction=args.bias_correction,
        bic_val_ratio=args.bic_val_ratio,
        bic_epochs=args.bic_epochs,
        bic_lr=args.bic_lr,
        bic_batch_size=args.bic_batch_size,
    )
    if args.dataset == "cifar100":
        return make_er_cifar100_protocol(n_tasks=args.n_tasks, **common)
    if args.dataset in ("cub200", "stanford_cars"):
        root = dataset_root(args.dataset) if args.root is None else args.root
        return make_er_finegrained_protocol(
            dataset=args.dataset,
            root=root,
            n_tasks=args.n_tasks,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            stanford_cars_split_policy=args.stanford_cars_split_policy,
            split_seed=args.split_seed,
            **common,
        )
    return make_er_leafnet_protocol(imagenet_only=args.imagenet_only, **common)


def _run_one(args: argparse.Namespace, run_id: int, seed: int, device: str) -> dict:
    common = dict(
        run_id=run_id,
        seed=seed,
        buffer_size=args.buffer_size,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        calibrate_diagonal=args.calibrate_diagonal,
        calibration_steps=args.calibration_steps,
        calibration_lr=args.calibration_lr,
        post_task_head_alignment=args.post_task_head_alignment,
        head_alignment_steps=args.head_alignment_steps,
        head_alignment_lr=args.head_alignment_lr,
        adaptive_head_alignment=args.adaptive_head_alignment,
        head_alignment_gap_low=args.head_alignment_gap_low,
        head_alignment_gap_high=args.head_alignment_gap_high,
        weight_alignment=args.weight_alignment,
        bias_correction=args.bias_correction,
        bic_val_ratio=args.bic_val_ratio,
        bic_epochs=args.bic_epochs,
        bic_lr=args.bic_lr,
        bic_batch_size=args.bic_batch_size,
    )
    if args.dataset == "cifar100":
        return run_er_cifar100(n_tasks=args.n_tasks, **common)
    if args.dataset in ("cub200", "stanford_cars"):
        root = dataset_root(args.dataset) if args.root is None else args.root
        return run_er_finegrained(
            dataset=args.dataset,
            root=root,
            n_tasks=args.n_tasks,
            class_order=args.class_order,
            class_order_seed=args.class_order_seed,
            stanford_cars_split_policy=args.stanford_cars_split_policy,
            split_seed=args.split_seed,
            **common,
        )
    return run_er_leafnet(imagenet_only=args.imagenet_only, **common)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experience Replay baseline")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["cifar100", "cub200", "stanford_cars", "leafnet"],
    )
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--buffer-size", type=int, default=5000)
    parser.add_argument("--epochs", "--n-epochs", dest="epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="xpu")
    parser.add_argument("--n-tasks", type=int, default=None)
    parser.add_argument("--class-order", choices=["sequential", "shuffled"], default="sequential")
    parser.add_argument("--class-order-seed", type=int, default=0)
    parser.add_argument(
        "--stanford-cars-split-policy",
        choices=["official_class_folders", "internal_stratified_train", "official_train_test"],
        default="official_class_folders",
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--imagenet-only", dest="imagenet_only", action="store_true", default=True)
    parser.add_argument("--tomato-stage1", dest="imagenet_only", action="store_false")
    parser.add_argument("--calibrate-diagonal", action="store_true")
    parser.add_argument("--calibration-steps", type=int, default=200)
    parser.add_argument("--calibration-lr", type=float, default=None)
    parser.add_argument("--post-task-head-alignment", action="store_true")
    parser.add_argument("--head-alignment-steps", type=int, default=100)
    parser.add_argument("--head-alignment-lr", type=float, default=None)
    parser.add_argument("--adaptive-head-alignment", action="store_true")
    parser.add_argument("--head-alignment-gap-low", type=float, default=10.0)
    parser.add_argument("--head-alignment-gap-high", type=float, default=35.0)
    parser.add_argument("--weight-alignment", action="store_true")
    parser.add_argument("--bias-correction", action="store_true")
    parser.add_argument("--bic-val-ratio", type=float, default=0.1)
    parser.add_argument("--bic-epochs", type=int, default=200)
    parser.add_argument("--bic-lr", type=float, default=0.01)
    parser.add_argument("--bic-batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()

    if args.adaptive_head_alignment:
        args.post_task_head_alignment = True
    if args.head_alignment_steps < 0:
        parser.error("--head-alignment-steps must be non-negative")
    if args.adaptive_head_alignment and args.head_alignment_gap_high <= args.head_alignment_gap_low:
        parser.error("--head-alignment-gap-high must be greater than --head-alignment-gap-low")
    if args.bias_correction and args.weight_alignment:
        parser.error("--bias-correction and --weight-alignment are mutually exclusive in v1")
    if args.bias_correction and args.post_task_head_alignment:
        parser.error("--bias-correction and head alignment are mutually exclusive in v1")
    if args.bias_correction and not (0.0 < args.bic_val_ratio < 1.0):
        parser.error("--bic-val-ratio must be in (0, 1)")
    if args.bias_correction and args.bic_epochs <= 0:
        parser.error("--bic-epochs must be positive when --bias-correction is enabled")
    if args.bias_correction and args.bic_batch_size <= 0:
        parser.error("--bic-batch-size must be positive when --bias-correction is enabled")
    if args.n_tasks is None:
        args.n_tasks = 10 if args.dataset == "cifar100" else (
            default_n_tasks(args.dataset) if args.dataset in ("cub200", "stanford_cars") else 14
        )

    device = _available_device(args.device)
    protocol_config = _build_protocol(args, device)
    protocol = attach_fingerprints(protocol_config)

    save_dir = Path(args.save_dir) if args.save_dir else _default_save_dir(args)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"ER {args.dataset}  runs={args.runs}  device={device}")
    print(f"  objective=CE(new task) + CE(replay old classes)")
    print(f"  buffer={args.buffer_size}  epochs={args.epochs}  lr={args.lr:g}")
    if args.dataset == "leafnet":
        print(f"  imagenet_only={args.imagenet_only}")
    if args.calibrate_diagonal:
        cal_lr = args.lr if args.calibration_lr is None else args.calibration_lr
        print(f"  rcal={args.calibration_steps}  calibration_lr={cal_lr:g}")
    if args.post_task_head_alignment:
        halign_lr = args.lr if args.head_alignment_lr is None else args.head_alignment_lr
        if args.adaptive_head_alignment:
            print(
                f"  head_align=adaptive  kmax={args.head_alignment_steps}  "
                f"gap={args.head_alignment_gap_low:g}..{args.head_alignment_gap_high:g}  "
                f"lr={halign_lr:g}  gap_source=train"
            )
        else:
            print(f"  head_align=fixed  steps={args.head_alignment_steps}  lr={halign_lr:g}")
    if args.weight_alignment:
        print("  weight_align=WA  method=mean_old_new_weight_norm  bias=unchanged")
    if args.bias_correction:
        print(
            f"  bias_correction=BiC  val_ratio={args.bic_val_ratio:g}  "
            f"epochs={args.bic_epochs}  lr={args.bic_lr:g}  batch={args.bic_batch_size}"
        )
    print(f"  save -> {save_dir}")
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
        t0 = time.time()
        try:
            result = _run_one(args, run_id, seed, device)
        except KeyboardInterrupt:
            print(f"\nInterrupted. Resume with --resume --save-dir {save_dir}")
            sys.exit(0)

        result.update(attach_fingerprints(protocol_config, run_id=run_id, seed=seed))
        all_results.append(result)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}  ({(time.time() - t0) / 60:.1f} min)")

    avg_accs = [r["avg_acc"] for r in all_results]
    bwts = [r["bwt"] for r in all_results]
    fms = [r["avg_forgetting"] for r in all_results]
    gaps = [r.get("mean_diagonal_gap") for r in all_results if r.get("mean_diagonal_gap") is not None]
    ds = [r.get("D") for r in all_results if r.get("D") is not None]
    ds_all = [r.get("D_all_tasks") for r in all_results if r.get("D_all_tasks") is not None]
    bwt_cals = [r.get("BWT_cal") for r in all_results if r.get("BWT_cal") is not None]
    net_cs = [r.get("net_crossing") for r in all_results if r.get("net_crossing") is not None]
    net_cs_all = [
        r.get("net_crossing_all_tasks")
        for r in all_results
        if r.get("net_crossing_all_tasks") is not None
    ]

    print(f'\n{"="*70}\nSUMMARY: {args.runs} runs\n{"="*70}')
    print(f"  Avg Acc: {np.mean(avg_accs):.2f} +/- {np.std(avg_accs, ddof=1) if len(avg_accs) > 1 else 0.0:.2f}%")
    print(f"  BWT:     {np.mean(bwts):+.2f} +/- {np.std(bwts, ddof=1) if len(bwts) > 1 else 0.0:.2f}%")
    print(f"  FM:      {np.mean(fms):.2f} +/- {np.std(fms, ddof=1) if len(fms) > 1 else 0.0:.2f}%")
    if gaps:
        print(f"  Gap:     {np.mean(gaps):.2f} +/- {np.std(gaps, ddof=1) if len(gaps) > 1 else 0.0:.2f} pp")
    if ds:
        print(f"  D:       {np.mean(ds):+.2f} +/- {np.std(ds, ddof=1) if len(ds) > 1 else 0.0:.2f} pp")
    if ds_all:
        print(f"  D_all:   {np.mean(ds_all):+.2f} +/- {np.std(ds_all, ddof=1) if len(ds_all) > 1 else 0.0:.2f} pp")
    if bwt_cals:
        print(f"  BWT_cal: {np.mean(bwt_cals):+.2f} +/- {np.std(bwt_cals, ddof=1) if len(bwt_cals) > 1 else 0.0:.2f} pp")
    if net_cs:
        print(f"  net x:   {np.mean(net_cs):+.2f} +/- {np.std(net_cs, ddof=1) if len(net_cs) > 1 else 0.0:.2f} pp")
    if net_cs_all:
        print(f"  net all: {np.mean(net_cs_all):+.2f} +/- {np.std(net_cs_all, ddof=1) if len(net_cs_all) > 1 else 0.0:.2f} pp")

    summary = {
        "method": f"er_{args.dataset}",
        "runs": args.runs,
        "buffer_size": args.buffer_size,
        "n_epochs": args.epochs,
        "lr": args.lr,
        "avg_acc": _mean_std(avg_accs),
        "bwt": _mean_std(bwts),
        "fm": _mean_std(fms),
        "mean_diagonal_gap": _mean_std(gaps),
        "D": _mean_std(ds),
        "D_all_tasks": _mean_std(ds_all),
        "BWT_cal": _mean_std(bwt_cals),
        "net_crossing": _mean_std(net_cs),
        "net_crossing_all_tasks": _mean_std(net_cs_all),
        **protocol,
        "all_results": all_results,
    }
    summary_path = save_dir / f"{_summary_name(args)}_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Summary -> {summary_path}")


if __name__ == "__main__":
    main()
