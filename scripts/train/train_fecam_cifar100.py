"""Command-line launcher for FeCAM on Seq-CIFAR-100."""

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
from src.trainers.fecam_cifar100_trainer import (
    make_fecam_cifar100_protocol,
    run_fecam_cifar100,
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--device", type=str, default="xpu")
    parser.add_argument("--n-tasks", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lambda-tukey", type=float, default=0.5)
    parser.add_argument("--gamma1", type=float, default=1.0)
    parser.add_argument("--gamma2", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()

    if args.runs <= 0:
        parser.error("--runs must be positive")

    device = _resolve_device(args.device)
    protocol_fields = attach_fingerprints(
        make_fecam_cifar100_protocol(
            n_tasks=args.n_tasks,
            batch_size=args.batch_size,
            device=device,
            lambda_tukey=args.lambda_tukey,
            gamma1=args.gamma1,
            gamma2=args.gamma2,
        )
    )

    save_dir = (
        Path(args.save_dir)
        if args.save_dir
        else ROOT / "reports" / "runs" / "fecam_cifar100"
    )
    save_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"FeCAM Seq-CIFAR-100  runs={args.runs}  device={device}")
    print(
        f"  params lambda_tukey={args.lambda_tukey:g}  "
        f"gamma1={args.gamma1:g}  gamma2={args.gamma2:g}"
    )
    print(f"  save -> {save_dir}")
    print("=" * 60)

    all_results = []
    seeds = [42 + i * 7 for i in range(args.runs)]
    for run_id, seed in enumerate(seeds, 1):
        out_path = save_dir / f"run_{run_id:02d}_result.json"
        if args.resume and out_path.exists():
            print(f"[Skip] Run {run_id}")
            with open(out_path, encoding="utf-8") as f:
                existing = json.load(f)
            require_matching_protocol(
                existing,
                protocol_fields["protocol_fingerprint"],
                context=str(out_path),
            )
            all_results.append(existing)
            continue

        print(f"\n{'=' * 60}\nRUN {run_id}/{args.runs}  seed={seed}\n{'=' * 60}")
        t0 = time.time()
        result = run_fecam_cifar100(
            run_id=run_id,
            seed=seed,
            batch_size=args.batch_size,
            device=device,
            n_tasks=args.n_tasks,
            lambda_tukey=args.lambda_tukey,
            gamma1=args.gamma1,
            gamma2=args.gamma2,
        )
        result.update(protocol_fields)
        all_results.append(result)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {out_path}  ({(time.time() - t0) / 60:.1f} min)")

    print(f"\n{'=' * 60}\nSUMMARY\n{'=' * 60}")
    avg_accs = [float(r["avg_acc"]) for r in all_results]
    bwts = [float(r["bwt"]) for r in all_results]
    fms = [float(r["avg_forgetting"]) for r in all_results]
    gaps = [float(r.get("mean_diagonal_gap", 0.0)) for r in all_results]

    if len(all_results) > 1:
        print(f"  Avg Acc: {np.mean(avg_accs):.2f} +/- {np.std(avg_accs, ddof=1):.2f}%")
        print(f"  BWT:     {np.mean(bwts):+.2f} +/- {np.std(bwts, ddof=1):.2f}%")
        print(f"  FM:      {np.mean(fms):.2f} +/- {np.std(fms, ddof=1):.2f}%")
        print(f"  Gap:     {np.mean(gaps):.2f} +/- {np.std(gaps, ddof=1):.2f} pp")
    else:
        print(
            f"  Avg Acc: {avg_accs[0]:.2f}%  BWT: {bwts[0]:+.2f}%  "
            f"FM: {fms[0]:.2f}%  Gap: {gaps[0]:.2f} pp"
        )

    summary = {
        "method": "fecam_cifar100",
        "runs": args.runs,
        **protocol_fields,
        "avg_acc": _stats(avg_accs),
        "bwt": _stats(bwts),
        "fm": _stats(fms),
        "mean_diagonal_gap": _stats(gaps),
        "D": None,
        "BWT_cal": None,
        "net_crossing": None,
        "calibration_status": "not_applicable_non_linear_mahalanobis_ncm",
        "all_results": all_results,
    }
    summary_path = save_dir / "fecam_cifar100_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n  Summary -> {summary_path}")


if __name__ == "__main__":
    main()
