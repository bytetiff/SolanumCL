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

from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol
from src.trainers.cwd_leafnet_trainer import (
    make_cwd_leafnet_protocol,
    run_cwd_leafnet,
)


def _mean_std(values):
    if not values:
        return {"mean": None, "std": None}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    }


def _float_token(value):
    return f"{value:g}".replace(".", "p")


def _collect_metric(results, key):
    return [r.get(key) for r in results if r.get(key) is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description="Protocol-adapted CwD on LeafNet Class-IL")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--buffer-size", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", "--cwd-weight", dest="consistency_weight", type=float, default=1.0)
    parser.add_argument("--war-weight", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--replay-ratio", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="xpu")
    parser.add_argument("--imagenet-only", action="store_true")
    parser.add_argument("--calibrate-diagonal", action="store_true")
    parser.add_argument("--calibration-steps", type=int, default=200)
    parser.add_argument("--calibration-lr", type=float, default=None)
    parser.add_argument("--post-task-head-alignment", action="store_true")
    parser.add_argument("--head-alignment-steps", type=int, default=100)
    parser.add_argument("--head-alignment-lr", type=float, default=None)
    parser.add_argument("--adaptive-head-alignment", action="store_true")
    parser.add_argument("--head-alignment-gap-low", type=float, default=10.0)
    parser.add_argument("--head-alignment-gap-high", type=float, default=35.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()

    if args.ce_weight < 0 or args.consistency_weight < 0 or args.war_weight < 0:
        parser.error("--ce-weight, --consistency-weight, and --war-weight must be non-negative")
    if args.temperature <= 0:
        parser.error("--temperature must be positive")
    if args.replay_ratio < 0:
        parser.error("--replay-ratio must be non-negative")
    if args.adaptive_head_alignment:
        args.post_task_head_alignment = True
    if args.head_alignment_steps < 0:
        parser.error("--head-alignment-steps must be non-negative")
    if (
        args.adaptive_head_alignment
        and args.head_alignment_gap_high <= args.head_alignment_gap_low
    ):
        parser.error("--head-alignment-gap-high must be greater than --head-alignment-gap-low")

    device = args.device
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        device = "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    sfx_parts = []
    if args.imagenet_only:
        sfx_parts.append("imgnet")
    if args.buffer_size != 5000:
        sfx_parts.append(f"buf{args.buffer_size}")
    if args.calibrate_diagonal:
        sfx_parts.append(f"rcal{args.calibration_steps}")
    if args.post_task_head_alignment:
        if args.adaptive_head_alignment:
            sfx_parts.append(
                f"adapthalign{args.head_alignment_steps}_gap"
                f"{_float_token(args.head_alignment_gap_low)}-"
                f"{_float_token(args.head_alignment_gap_high)}"
            )
        else:
            sfx_parts.append(f"halign{args.head_alignment_steps}")
    sfx = ("_" + "_".join(sfx_parts)) if sfx_parts else ""

    save_dir = (
        Path(args.save_dir)
        if args.save_dir
        else ROOT / "reports" / "runs" / f"cwd_leafnet{sfx}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    protocol_config = make_cwd_leafnet_protocol(
        buffer_size=args.buffer_size,
        n_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        ce_weight=args.ce_weight,
        consistency_weight=args.consistency_weight,
        war_weight=args.war_weight,
        temperature=args.temperature,
        replay_ratio=args.replay_ratio,
        device=device,
        imagenet_only=args.imagenet_only,
        calibrate_diagonal=args.calibrate_diagonal,
        calibration_steps=args.calibration_steps,
        calibration_lr=args.calibration_lr,
        post_task_head_alignment=args.post_task_head_alignment,
        head_alignment_steps=args.head_alignment_steps,
        head_alignment_lr=args.head_alignment_lr,
        adaptive_head_alignment=args.adaptive_head_alignment,
        head_alignment_gap_low=args.head_alignment_gap_low,
        head_alignment_gap_high=args.head_alignment_gap_high,
    )
    protocol = attach_fingerprints(protocol_config)

    print("=" * 70)
    print(f"CwD LeafNet: {args.runs} runs")
    print(f"  device={device}  buffer={args.buffer_size}  epochs={args.epochs}")
    print(
        f"  ce={args.ce_weight:g}  consistency={args.consistency_weight:g}  "
        f"war={args.war_weight:g}  temp={args.temperature:g}  "
        f"replay_ratio={args.replay_ratio:g}"
    )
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
    print(f"  save -> {save_dir}")
    print("=" * 70)

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]
    for run_id, seed in enumerate(seeds, 1):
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
            result = run_cwd_leafnet(
                run_id=run_id,
                seed=seed,
                buffer_size=args.buffer_size,
                n_epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                ce_weight=args.ce_weight,
                consistency_weight=args.consistency_weight,
                war_weight=args.war_weight,
                temperature=args.temperature,
                replay_ratio=args.replay_ratio,
                device=device,
                imagenet_only=args.imagenet_only,
                calibrate_diagonal=args.calibrate_diagonal,
                calibration_steps=args.calibration_steps,
                calibration_lr=args.calibration_lr,
                post_task_head_alignment=args.post_task_head_alignment,
                head_alignment_steps=args.head_alignment_steps,
                head_alignment_lr=args.head_alignment_lr,
                adaptive_head_alignment=args.adaptive_head_alignment,
                head_alignment_gap_low=args.head_alignment_gap_low,
                head_alignment_gap_high=args.head_alignment_gap_high,
            )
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
    gaps = _collect_metric(all_results, "mean_diagonal_gap")
    ds = _collect_metric(all_results, "D")
    ds_all = _collect_metric(all_results, "D_all_tasks")
    bwt_cals = _collect_metric(all_results, "BWT_cal")
    net_cs = _collect_metric(all_results, "net_crossing")
    net_cs_all = _collect_metric(all_results, "net_crossing_all_tasks")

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

    task_names = all_results[0]["task_names"]
    print("\n  Per-task accuracy:")
    for name in task_names:
        vals = [r["accuracy"].get(name, 0.0) for r in all_results]
        print(
            f"    {name:20s}: {np.mean(vals):.2f} +/- "
            f"{np.std(vals, ddof=1) if len(vals) > 1 else 0.0:.2f}%"
        )

    summary = {
        "method": f"cwd_leafnet{sfx}",
        "runs": args.runs,
        "imagenet_only": args.imagenet_only,
        "buffer_size": args.buffer_size,
        "n_epochs": args.epochs,
        "lr": args.lr,
        "ce_weight": args.ce_weight,
        "consistency_weight": args.consistency_weight,
        "war_weight": args.war_weight,
        "temperature": args.temperature,
        "replay_ratio": args.replay_ratio,
        "avg_acc": _mean_std(avg_accs),
        "bwt": _mean_std(bwts),
        "fm": _mean_std(fms),
        "mean_diagonal_gap": _mean_std(gaps),
        "D": _mean_std(ds),
        "D_all_tasks": _mean_std(ds_all),
        "BWT_cal": _mean_std(bwt_cals),
        "net_crossing": _mean_std(net_cs),
        "net_crossing_all_tasks": _mean_std(net_cs_all),
        "per_task": {
            name: {
                "mean": float(np.mean([r["accuracy"].get(name, 0) for r in all_results])),
                "std": float(
                    np.std([r["accuracy"].get(name, 0) for r in all_results], ddof=1)
                    if len(all_results) > 1
                    else 0
                ),
            }
            for name in task_names
        },
        **protocol,
        "all_results": all_results,
    }
    summary_name = "cwd_leafnet"
    if args.calibrate_diagonal:
        summary_name += f"_rcal{args.calibration_steps}"
    if args.post_task_head_alignment:
        if args.adaptive_head_alignment:
            summary_name += (
                f"_adapthalign{args.head_alignment_steps}"
                f"_gap{_float_token(args.head_alignment_gap_low)}-"
                f"{_float_token(args.head_alignment_gap_high)}"
            )
        else:
            summary_name += f"_halign{args.head_alignment_steps}"
    summary_path = save_dir / f"{summary_name}_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Summary -> {summary_path}")


if __name__ == "__main__":
    main()


