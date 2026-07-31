
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent

ACC = {
    "Naive FT": {
        "PV": (59.57, 6.14), "PD": (53.48, 5.25), "TV": (50.38, 9.00),
        "Avg": (54.48, 5.04), "BWT": (-25.34, 5.35),
    },
    "EWC": {
        "PV": (50.96, 8.30), "PD": (46.52, 5.30), "TV": (88.39, 1.34),
        "Avg": (61.95, 3.49), "BWT": (-32.15, 5.47),
    },
    "InfLoRA": {
        "PV": (99.78, 0.02), "PD": (53.64, 1.06), "TV": (55.74, 1.02),
        "Avg": (69.72, 0.42), "BWT": (-0.04, 0.00),
    },
    "EASE": {
        "PV": (99.78, 0.06), "PD": (55.61, 2.77), "TV": (65.59, 1.71),
        "Avg": (73.66, 1.26), "BWT": (-1.14, 0.83),
    },
    "SGFR v2": {
        "PV": (97.32, 1.07), "PD": (47.12, 1.95), "TV": (67.07, 0.63),
        "Avg": (70.50, 0.86), "BWT": (-6.23, 1.68),
    },
    "SGFR P-Size": {
        "PV": (98.23, 0.37), "PD": (46.67, 2.42), "TV": (67.41, 0.57),
        "Avg": (70.77, 0.98), "BWT": (-3.80, 1.65),
    },
}

# EWC and InfLoRA share the same backbone as Naive FT / EASE resp.
# SGFR P-Size shares backbone with SGFR v2.
METHODS_ORDER = ["Naive FT", "EWC", "EASE", "InfLoRA", "SGFR v2", "SGFR P-Size"]

# Loaded below from inference_profiling.json; missing entries filled manually
INF_RAW = {
    "Naive FT":   {"ms_b1":  7.13, "peak_mb": 297.86, "adapter_mb": 0.0,   "buffer_mb": 0.0,   "n_cil": 27_831_663},
    "EWC":        {"ms_b1":  7.18, "peak_mb": 351.84, "adapter_mb": 0.0,   "buffer_mb": 0.0,   "n_cil": 27_831_663},
    "EASE":       {"ms_b1": 40.43, "peak_mb": 467.90, "adapter_mb": 8.644, "buffer_mb": 0.103, "n_cil":  2_265_984},
    "InfLoRA":    {"ms_b1": 39.26, "peak_mb": 525.12, "adapter_mb": 5.273, "buffer_mb": 0.103, "n_cil":  1_382_400},
    "SGFR v2":    {"ms_b1":  7.49, "peak_mb": 406.37, "adapter_mb": 0.0,   "buffer_mb": 2.153, "n_cil":     11_535},
    "SGFR P-Size":{"ms_b1":  7.49, "peak_mb": 406.37, "adapter_mb": 0.0,   "buffer_mb": 2.153, "n_cil":     11_535},
}


def load_inf():
    """Override INF_RAW with values from inference_profiling.json where available."""
    path = ROOT / "reports" / "inference_profiling.json"
    if not path.exists():
        return INF_RAW.copy()

    with open(path) as f:
        data = json.load(f)
    results = data.get("results", [])

    mapping = {
        "Naive FT":     "Naive FT",
        "EWC":          "EWC",
        "EASE (Class-IL)": "EASE",
        "InfLoRA":      "InfLoRA",
        "SGFR v2":      "SGFR v2",
    }
    inf = INF_RAW.copy()
    for row in results:
        key = mapping.get(row["method"])
        if key:
            inf[key] = {
                "ms_b1":      row["ms_b1"],
                "peak_mb":    row["peak_mb"],
                "adapter_mb": row.get("adapter_mb", 0.0),
                "buffer_mb":  row.get("buffer_mb", 0.0),
                "n_cil":      row["n_cil"],
            }
    # P-Size uses same inference as SGFR v2
    inf["SGFR P-Size"] = inf["SGFR v2"].copy()
    return inf


def compute_cle(acc: dict, inf: dict, alpha=0.5, beta=0.3, gamma=0.2):
    """
    Returns dict with CLE score and components for each method.
    """
    methods = METHODS_ORDER

    # Raw values
    avgs  = {m: acc[m]["Avg"][0] for m in methods}
    bwts  = {m: abs(acc[m]["BWT"][0]) for m in methods}
    lats  = {m: inf[m]["ms_b1"] for m in methods}
    mems  = {m: inf[m]["peak_mb"] + inf[m]["adapter_mb"] + inf[m]["buffer_mb"] for m in methods}
    pars  = {m: inf[m]["n_cil"] for m in methods}

    avg_max = max(avgs.values())
    bwt_max = max(bwts.values())
    lat_max = max(lats.values())
    mem_max = max(mems.values())
    par_max = max(pars.values())

    scores = {}
    for m in methods:
        lat_n = lats[m] / lat_max
        mem_n = mems[m] / mem_max
        par_n = pars[m] / par_max
        cost  = 0.5 * lat_n + 0.3 * mem_n + 0.2 * par_n

        cost_min = min(
            0.5 * lats[k] / lat_max + 0.3 * mems[k] / mem_max + 0.2 * pars[k] / par_max
            for k in methods
        )

        c_acc  = avgs[m] / avg_max
        c_bwt  = 1.0 - bwts[m] / bwt_max
        c_cost = cost_min / cost

        cle = alpha * c_acc + beta * c_bwt + gamma * c_cost

        scores[m] = {
            "avg_acc":     avgs[m],
            "bwt":         acc[m]["BWT"][0],
            "ms_b1":       lats[m],
            "mem_total_mb": mems[m],
            "n_cil":       pars[m],
            "cost":        cost,
            "c_acc":       round(c_acc,  4),
            "c_bwt":       round(c_bwt,  4),
            "c_cost":      round(c_cost, 4),
            "cle":         round(cle,    4),
            "weighted": {
                "acc":  round(alpha * c_acc,  4),
                "bwt":  round(beta  * c_bwt,  4),
                "cost": round(gamma * c_cost, 4),
            },
        }

    return scores


COLORS_STACK = {
    "acc":  "#4C72B0",   # blue
    "bwt":  "#55A868",   # green
    "cost": "#DD8452",   # orange
}

METHOD_LABELS = {
    "Naive FT":    "Naive FT",
    "EWC":         "EWC",
    "EASE":        "EASE",
    "InfLoRA":     "InfLoRA",
    "SGFR v2":     "SGFR v2",
    "SGFR P-Size": "SGFR\nP-Size",
}


def plot_cle(scores: dict, out_path: Path):
    methods_sorted = sorted(scores.keys(), key=lambda m: scores[m]["cle"], reverse=True)
    labels = [METHOD_LABELS[m] for m in methods_sorted]

    acc_vals  = [scores[m]["weighted"]["acc"]  for m in methods_sorted]
    bwt_vals  = [scores[m]["weighted"]["bwt"]  for m in methods_sorted]
    cost_vals = [scores[m]["weighted"]["cost"] for m in methods_sorted]
    cle_vals  = [scores[m]["cle"]              for m in methods_sorted]

    x = np.arange(len(methods_sorted))
    height = 0.55

    fig, ax = plt.subplots(figsize=(8, 3.8))
    fig.patch.set_facecolor("white")

    b1 = ax.barh(x, acc_vals,  height, label="Accuracy (α=0.5)", color=COLORS_STACK["acc"],  left=0)
    b2 = ax.barh(x, bwt_vals,  height, label="BWT (β=0.3)",      color=COLORS_STACK["bwt"],
                 left=acc_vals)
    b3 = ax.barh(x, cost_vals, height, label="Efficiency (γ=0.2)", color=COLORS_STACK["cost"],
                 left=[a + b for a, b in zip(acc_vals, bwt_vals)])

    # CLE total label
    for i, (m, cle) in enumerate(zip(methods_sorted, cle_vals)):
        ax.text(cle + 0.005, i, f"{cle:.3f}", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(x)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("CLE score (0–1)", fontsize=10)
    ax.set_title("Continual Learning Efficiency (CLE)\n"
                 r"CLE = 0.5·$\hat{Avg}$ + 0.3·$\hat{BWT}$ + 0.2·$\hat{Cost}^{-1}$",
                 fontsize=11, pad=8)
    ax.set_xlim(0, 0.85)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.invert_yaxis()

    plt.tight_layout(pad=0.8)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out_path}")


IMPROVEMENTS = [
    # name,             complexity (1-3), delta_bwt (%), delta_avg (%), color
    ("NCM head",              1,   5.0,   1.5,  "#4C72B0"),
    ("Cosine head",           1,   1.5,   0.5,  "#4C72B0"),
    ("P-Variance budget",     1,   1.5,   0.5,  "#55A868"),
    ("P-SVD budget",          1,   1.5,   0.5,  "#55A868"),
    ("Class-balanced replay", 1,   0.8,   0.3,  "#DD8452"),
    ("Online CL (reservoir)", 3,   8.0,   3.0,  "#C44E52"),
]

COMPLEXITY_LABELS = {1: "Low", 2: "Medium", 3: "High"}


def plot_improvement_paths(out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor("white")

    seen = set()
    for name, complexity, d_bwt, d_avg, color in IMPROVEMENTS:
        size = 120 + d_avg * 80
        ax.scatter(complexity, d_bwt, s=size, color=color, alpha=0.85,
                   edgecolors="white", linewidths=1.2, zorder=3)
        # Offset labels to avoid overlap
        offset_x = 0.08 if complexity < 3 else -0.12
        offset_y = 0.2
        ax.annotate(name, (complexity, d_bwt),
                    xytext=(complexity + offset_x, d_bwt + offset_y),
                    fontsize=9, ha="left" if complexity < 3 else "right",
                    va="bottom", color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.8))

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f"{v}\n({COMPLEXITY_LABELS[v]})" for v in [1, 2, 3]], fontsize=10)
    ax.set_xlabel("Implementation complexity", fontsize=11)
    ax.set_ylabel("Expected ΔBWT improvement, %", fontsize=11)
    ax.set_title("SGFR improvement paths\n(bubble size ∝ expected ΔAvg accuracy)",
                 fontsize=11, pad=8)
    ax.set_xlim(0.5, 3.8)
    ax.set_ylim(-0.5, 10.5)
    ax.grid(linestyle="--", linewidth=0.6, alpha=0.45)

    # Legend: bubble size
    for d_avg, label in [(0.3, "ΔAvg < 0.5%"), (1.5, "ΔAvg ≈ 1.5%"), (3.0, "ΔAvg ≈ 3%")]:
        size = 120 + d_avg * 80
        ax.scatter([], [], s=size, color="#999999", alpha=0.7, label=label)
    ax.legend(title="Bubble size", fontsize=8.5, title_fontsize=9,
              loc="upper left", framealpha=0.9)

    plt.tight_layout(pad=0.8)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    inf = load_inf()
    scores = compute_cle(ACC, inf)

    # Save JSON
    out_json = ROOT / "reports" / "cle_scores.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"Saved: {out_json}")

    # Print table
    print(f"\n{'Method':<16} {'Avg':>6} {'BWT':>7} {'c_acc':>6} {'c_bwt':>6} {'c_cost':>7} {'CLE':>6}")
    print("-" * 62)
    for m in sorted(scores, key=lambda x: scores[x]["cle"], reverse=True):
        s = scores[m]
        print(f"{m:<16} {s['avg_acc']:>6.2f} {s['bwt']:>7.2f} "
              f"{s['c_acc']:>6.3f} {s['c_bwt']:>6.3f} {s['c_cost']:>7.3f} {s['cle']:>6.3f}")

    # Plots
    plots_dir = ROOT / "reports" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_cle(scores, plots_dir / "fig_cle.png")
    plot_improvement_paths(plots_dir / "fig_improvement_paths.png")


if __name__ == "__main__":
    main()
