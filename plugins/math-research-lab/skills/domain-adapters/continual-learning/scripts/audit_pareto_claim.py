import argparse
import math
from pathlib import Path

from recompute_metrics import compute_metrics, find_json_files, find_matrix, load_json, normalize_matrix


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_aggregate_result(obj):
    return isinstance(obj, dict) and "run_id" not in obj and is_number(obj.get("runs"))


def load_run_metrics(path, orientation=None, include_aggregate=False):
    runs = []
    for json_path in find_json_files(path):
        obj = load_json(json_path)
        if is_aggregate_result(obj) and not include_aggregate:
            continue
        raw = find_matrix(obj)
        if raw is None:
            continue
        metrics = compute_metrics(normalize_matrix(raw), orientation)
        components = faa_components(metrics)
        runs.append(
            {
                "path": Path(json_path),
                "run_id": obj.get("run_id") if isinstance(obj, dict) else None,
                "seed": obj.get("seed") if isinstance(obj, dict) else None,
                "metrics": metrics,
                "components": components,
            }
        )
    return sorted(runs, key=run_sort_key)


def run_sort_key(run):
    run_id = run["run_id"]
    if run_id is not None:
        return (0, str(run_id), str(run["path"]))
    seed = run["seed"]
    if seed is not None:
        return (1, str(seed), str(run["path"]))
    return (2, str(run["path"]))


def faa_components(metrics):
    n = metrics["n_tasks"]
    old_diag_sum = sum(metrics["diagonal"][: n - 1])
    bwt_component = (n - 1) * metrics["bwt"]
    final_task = metrics["final"][n - 1]
    reconstructed_faa = (old_diag_sum + bwt_component + final_task) / n
    return {
        "old_diag_sum": old_diag_sum,
        "bwt_component": bwt_component,
        "final_task": final_task,
        "reconstructed_faa": reconstructed_faa,
        "decomposition_error": reconstructed_faa - metrics["faa"],
    }


def mean(values):
    return sum(values) / len(values)


def std(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((value - m) ** 2 for value in values) / (len(values) - 1))


def summarize_runs(runs):
    return {
        "n": len(runs),
        "tasks": runs[0]["metrics"]["n_tasks"] if runs else 0,
        "faa": mean([run["metrics"]["faa"] for run in runs]),
        "faa_std": std([run["metrics"]["faa"] for run in runs]),
        "bwt": mean([run["metrics"]["bwt"] for run in runs]),
        "bwt_std": std([run["metrics"]["bwt"] for run in runs]),
        "old_diag_sum": mean([run["components"]["old_diag_sum"] for run in runs]),
        "bwt_component": mean([run["components"]["bwt_component"] for run in runs]),
        "final_task": mean([run["components"]["final_task"] for run in runs]),
        "decomposition_error": max(abs(run["components"]["decomposition_error"]) for run in runs),
    }


def print_summary(label, summary):
    print(f"{label}: runs={summary['n']} tasks={summary['tasks']}")
    print(f"  FAA={summary['faa']:.4f} +/- {summary['faa_std']:.4f}")
    print(f"  BWT={summary['bwt']:.4f} +/- {summary['bwt_std']:.4f}")
    print(
        "  FAA components: "
        f"old_diag_sum={summary['old_diag_sum']:.4f}, "
        f"bwt_component={summary['bwt_component']:.4f}, "
        f"final_task={summary['final_task']:.4f}"
    )
    print(f"  max_decomposition_error={summary['decomposition_error']:+.8f}")


def compare_summaries(method, baseline):
    tasks = method["tasks"]
    if tasks != baseline["tasks"]:
        raise ValueError(f"task-count mismatch: method has {tasks}, baseline has {baseline['tasks']}")
    return {
        "delta_faa": method["faa"] - baseline["faa"],
        "delta_bwt": method["bwt"] - baseline["bwt"],
        "delta_old_diag_sum": method["old_diag_sum"] - baseline["old_diag_sum"],
        "delta_bwt_component": method["bwt_component"] - baseline["bwt_component"],
        "delta_final_task": method["final_task"] - baseline["final_task"],
        "delta_faa_from_components": (
            method["old_diag_sum"]
            - baseline["old_diag_sum"]
            + method["bwt_component"]
            - baseline["bwt_component"]
            + method["final_task"]
            - baseline["final_task"]
        )
        / tasks,
    }


def print_comparison(delta, epsilon_faa, epsilon_bwt):
    print("comparison:")
    print(f"  Delta_FAA={delta['delta_faa']:+.4f}  threshold={epsilon_faa:+.4f}")
    print(f"  Delta_BWT={delta['delta_bwt']:+.4f}  threshold={epsilon_bwt:+.4f}")
    print(
        "  Delta_FAA components: "
        f"old_diag_sum={delta['delta_old_diag_sum']:+.4f}, "
        f"bwt_component={delta['delta_bwt_component']:+.4f}, "
        f"final_task={delta['delta_final_task']:+.4f}"
    )
    print(f"  Delta_FAA_from_components={delta['delta_faa_from_components']:+.4f}")
    passed = delta["delta_faa"] > epsilon_faa and delta["delta_bwt"] > epsilon_bwt
    print(f"  Pareto claim passes thresholds: {'yes' if passed else 'no'}")


def main():
    parser = argparse.ArgumentParser(
        description="Audit the claim that a method improves both FAA and BWT over a baseline."
    )
    parser.add_argument("--method", required=True, help="JSON file or directory for the method being audited")
    parser.add_argument("--baseline", required=True, help="JSON file or directory for the baseline")
    parser.add_argument("--method-label", default="method")
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--epsilon-faa", type=float, default=0.0)
    parser.add_argument("--epsilon-bwt", type=float, default=0.0)
    parser.add_argument("--orientation", choices=["task_by_checkpoint", "checkpoint_by_task"], default=None)
    parser.add_argument("--include-aggregate", action="store_true")
    args = parser.parse_args()

    method_runs = load_run_metrics(args.method, args.orientation, args.include_aggregate)
    baseline_runs = load_run_metrics(args.baseline, args.orientation, args.include_aggregate)
    if not method_runs:
        raise SystemExit("No usable method matrices found.")
    if not baseline_runs:
        raise SystemExit("No usable baseline matrices found.")

    method_summary = summarize_runs(method_runs)
    baseline_summary = summarize_runs(baseline_runs)
    print_summary(args.method_label, method_summary)
    print_summary(args.baseline_label, baseline_summary)
    print_comparison(compare_summaries(method_summary, baseline_summary), args.epsilon_faa, args.epsilon_bwt)


if __name__ == "__main__":
    main()

