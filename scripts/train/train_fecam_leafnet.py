"""Command-line launcher for FeCAM on LeafNet Class-IL."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from src.protocol_fingerprint import attach_fingerprints, require_matching_protocol
from src.trainers.fecam_leafnet_trainer import (
    make_fecam_leafnet_protocol,
    run_fecam_leafnet,
)


def _resolve_device(device: str) -> str:
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def _stats(values: list[float]) -> dict:
    return {
        "mean": float(np.mean(values)) if values else 0.0,
        "std": float(np.std(values, ddof=1) if len(values) > 1 else 0.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="FeCAM on LeafNet Class-IL")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="xpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument(
        "--imagenet-only",
        action="store_true",
        help="Use ImageNet ConvNeXt-Tiny without Stage-1 Tomato warmstart",
    )
    parser.add_argument("--lambda-tukey", type=float, default=0.5)
    parser.add_argument("--gamma1", type=float, default=1.0)
    parser.add_argument("--gamma2", type=float, default=1.0)
    args = parser.parse_args()

    if args.runs <= 0:
        parser.error("--runs must be positive")

    device = _resolve_device(args.device)
    sfx_parts = []
    if args.imagenet_only:
        sfx_parts.append("imgnet")
    if args.lambda_tukey != 0.5:
        sfx_parts.append(f"tk{args.lambda_tukey}")
    sfx = "_" + "_".join(sfx_parts) if sfx_parts else ""

    save_dir = (
        Path(args.save_dir)
        if args.save_dir
        else ROOT / "reports" / "runs" / f"fecam_leafnet{sfx}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    protocol_config = make_fecam_leafnet_protocol(
        batch_size=args.batch_size,
        device=device,
        imagenet_only=args.imagenet_only,
        lambda_tukey=args.lambda_tukey,
        gamma1=args.gamma1,
        gamma2=args.gamma2,
    )
    protocol = attach_fingerprints(protocol_config)

    print("=" * 70)
    print(f"FeCAM LeafNet: {args.runs} runs")
    print(
        f"  device={device}  lambda_tukey={args.lambda_tukey:g}  "
        f"gamma1={args.gamma1:g}  gamma2={args.gamma2:g}"
    )
    print(f"  imagenet_only={args.imagenet_only}  save -> {save_dir}")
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
            result = run_fecam_leafnet(
                run_id=run_id,
                seed=seed,
                batch_size=args.batch_size,
                device=device,
                imagenet_only=args.imagenet_only,
                lambda_tukey=args.lambda_tukey,
                gamma1=args.gamma1,
                gamma2=args.gamma2,
                save_dir=save_dir / "checkpoints",
            )
        except KeyboardInterrupt:
            print(
                f"\nInterrupted. Resume with: python scripts/train/train_fecam_leafnet.py "
                f"--runs {args.runs} --save-dir {save_dir} --resume"
                + (" --imagenet-only" if args.imagenet_only else "")
            )
            sys.exit(0)

        result.update(attach_fingerprints(protocol_config, run_id=run_id, seed=seed))
        all_results.append(result)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}  ({(time.time() - t0) / 60:.1f} min)")

    print(f'\n{"="*70}\nSUMMARY: {args.runs} runs\n{"="*70}')
    avg_accs = [float(r["avg_acc"]) for r in all_results]
    bwts = [float(r["bwt"]) for r in all_results]
    fms = [float(r["avg_forgetting"]) for r in all_results]
    gaps = [float(r.get("mean_diagonal_gap", 0.0)) for r in all_results]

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

    classifier_mb = float(all_results[0].get("classifier_mb", 0.0))
    print(f"  Classifier memory: {classifier_mb:.1f} MB")

    task_names = all_results[0]["task_names"]
    print("\n  Per-task accuracy:")
    for name in task_names:
        vals = [float(r["accuracy"].get(name, 0.0)) for r in all_results]
        print(
            f"    {name:20s}: {np.mean(vals):.2f} +/- "
            f"{np.std(vals, ddof=1) if len(vals) > 1 else 0.0:.2f}%"
        )

    summary = {
        "method": f"fecam_leafnet{sfx}",
        "runs": args.runs,
        "imagenet_only": args.imagenet_only,
        "lambda_tukey": args.lambda_tukey,
        "gamma1": args.gamma1,
        "gamma2": args.gamma2,
        **protocol,
        "avg_acc": _stats(avg_accs),
        "bwt": _stats(bwts),
        "fm": _stats(fms),
        "mean_diagonal_gap": _stats(gaps),
        "D": None,
        "BWT_cal": None,
        "net_crossing": None,
        "calibration_status": "not_applicable_non_linear_mahalanobis_ncm",
        "classifier_mb": classifier_mb,
        "per_task": {
            name: _stats([float(r["accuracy"].get(name, 0.0)) for r in all_results])
            for name in task_names
        },
        "all_results": all_results,
    }
    summary_path = save_dir / f"fecam_leafnet{sfx}_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Summary -> {summary_path}")


if __name__ == "__main__":
    main()
