
import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT  = ROOT / "reports" / "icdm-2026" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

_METHOD_STYLES = [
    dict(name="Finetuning", color="#6C8EBF", hatch=""),
    dict(name="GACL",       color="#9B6B9B", hatch=".."),
    dict(name="EASE",       color="#82B366", hatch="//"),
    dict(name="DER++",      color="#4DB6D4", hatch="\\\\"),
    dict(name="SGFR",       color="#D6A520", hatch="xx"),
    dict(name="FeCAM",      color="#66BB6A", hatch=""),
    dict(name="CODA-P",     color="#C77CFF", hatch="--"),
]

METHODS = [s["name"]  for s in _METHOD_STYLES]
COLORS  = [s["color"] for s in _METHOD_STYLES]
HATCHES = [s["hatch"] for s in _METHOD_STYLES]

HEATMAP_METHODS = [
    "Finetuning", "GACL", "EASE", "DER++", "FeCAM", "CODA-P", "SGFR"
]
HEATMAP_LABELS = [
    "Finetuning", "GACL", "EASE", "DER++", "FeCAM", "CODA-P",
    "Proposed SGFR",
]

# FAA  = Final Average Accuracy across 14 tasks
# BWT  = Backward Transfer (positive = backward improvement)

ACC = {
    "Finetuning": {
        "FAA": (36.07400, 0.30969),
        "BWT": (-25.84040, 0.87935),
        "FM":  (25.84040, 0.87918),
    },
    "GACL": {
        "FAA": (78.72962, 4.83585),
        "BWT": (-9.46670, 3.08767),
        "FM":  (9.26980, 2.39015),
    },
    "EASE": {
        "FAA": (79.63056, 1.88300),
        "BWT": (-10.91240, 1.97631),
        "FM":  (10.91240, 1.97631),
    },
    "DER++": {                          # 10 runs
        "FAA": (84.47, 0.60),
        "BWT": (19.22, 0.97),
        "FM":  ( 1.76, 0.34),
    },
    "SGFR": {                           # 10 runs, ae5000, standard BWT formula
        "FAA": (81.65, 0.60),
        "BWT": (42.70, 1.14),
        "FM":  ( 1.63, 0.30),
    },
    "FeCAM": {                          # 10 runs
        "FAA": (92.09808, 0.32671),
        "BWT": (-0.46390, 0.07994),
        "FM":  ( 0.46390, 0.07994),
    },
    "CODA-P": {                         # 10 runs, ViT-B/16 prompt baseline
        "FAA": (30.13, 1.51),
        "BWT": (-30.15, 3.06),
        "FM":  (30.68, 3.27),
    },
}

TASK_NAMES = [
    "Tomato", "Potato", "Pepper", "Apple", "Grape", "Cassava",
    "Mango", "Cashew", "Coffee", "Tea", "OtherBig", "Other", "Maize", "Sugarcane",
]

PER_TASK = {
    "Finetuning": [24.094,  0.683,  1.075,  3.849, 26.024, 25.312,
                   56.786,  9.091, 99.683, 15.810, 28.917, 85.280, 70.698, 57.734],
    "GACL":       [85.468, 60.634, 66.398, 68.410, 68.090, 75.312,
                   86.178, 79.116, 99.001, 80.614, 96.524, 75.675, 88.715, 72.079],
    "EASE":       [45.254, 56.390, 87.473, 68.201, 66.260, 76.125,
                   96.964, 70.664, 95.789, 98.101, 97.848, 85.239, 86.072, 84.449],
    "DER++":      [82.64, 73.76, 85.27, 80.50, 77.56, 84.37,   # 10 runs
                   94.89, 84.08, 99.82, 86.09, 97.30, 91.41, 89.97, 54.99],
    "SGFR":       [54.619, 83.902, 88.710, 87.448, 71.063, 75.488,   # 10 runs, ae5000
                   93.096, 83.047, 95.832, 95.531, 96.613, 70.896, 85.562, 63.895],
    "FeCAM":      [83.054, 86.195, 93.118, 90.418, 78.445, 90.019,   # 10 runs
                   97.214, 91.007, 99.839, 98.771, 99.011, 94.106, 91.164, 91.310],
    "CODA-P":     [13.932, 0.049, 0.000, 0.042, 6.949, 10.359,
                   32.143, 7.813, 93.317, 3.687, 16.217, 86.426, 87.158, 63.680],
}

# FeCAM adds Mahalanobis NCM (~0.5ms overhead, estimated). No benchmark measured.
# DER++: linear head, identical to SGFR/Finetuning pipeline.
INF = {
    "Finetuning": {"ms_b1":   7.09, "ms_b32":  0.44, "adapter_mb":  0.00, "buf_mb":  0.00,
                   "n_cil":     67_672},   # frozen backbone, only expanding linear head
    "GACL":       {"ms_b1":   6.80, "ms_b32":  0.67, "adapter_mb":  0.00, "buf_mb":  5.26,
                   "n_cil":    657_408},
    "EASE":       {"ms_b1": 175.30, "ms_b32":  8.71, "adapter_mb": 21.15, "buf_mb":  0.00,
                   "n_cil": 10_574_592},
    "DER++":      {"ms_b1":   7.84, "ms_b32":  0.46, "adapter_mb":  0.00, "buf_mb": 17.10,
                   "n_cil":     67_672},
    "SGFR":       {"ms_b1":   7.84, "ms_b32":  0.46, "adapter_mb":  0.00, "buf_mb": 13.52,
                   "n_cil":     67_672},
    "FeCAM":      {"ms_b1":  14.40, "ms_b32":  0.888, "adapter_mb":  0.00, "buf_mb": 207.89,
                   "n_cil":         0},    # NCM has 0 trainable params; +6.7ms vs linear head
    "CODA-P":     {"ms_b1":  29.32, "ms_b32":  2.80, "adapter_mb": 21.50, "buf_mb":  0.00,
                   "n_cil":  5_443_672},   # ViT-B/16 prompts + expanding head
}

# EASE: elapsed_s unreliable for resumed runs; using terminal log (~118 min/run)
TRAIN_S = {
    "Finetuning": (5562.2,   81.2),
    "GACL":       ( 498.5,   22.4),
    "EASE":       (7080.0,  300.0),   # ~118 min/run (terminal log estimate)
    "DER++":      (2038.9,    0.0),   # 1 run
    "SGFR":       ( 604.7,   12.7),
    "FeCAM":      ( 523.0,   21.3),   # 10 runs
    "CODA-P":     (10110.0,  220.0),   # 10 runs
}


def plot_faa_bars():
    x = np.arange(len(METHODS))
    means = [ACC[m]["FAA"][0] for m in METHODS]
    stds  = [ACC[m]["FAA"][1] for m in METHODS]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(x, means, 0.55, color=COLORS, hatch=HATCHES,
                  edgecolor="#333333", linewidth=0.9,
                  yerr=stds, capsize=6,
                  error_kw={"elinewidth": 1.4, "ecolor": "#333333"})

    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                m + s + 1.2, f"{m:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    # Omitted as experiment result is unreliable.

    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, fontsize=12)
    ax.set_ylabel("Final Average Accuracy, %", fontsize=12)
                 # fontsize=13, pad=10)
    ax.set_ylim(0, 100)
    ax.axhline(100, color="#aaaaaa", lw=0.8, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    handles = [mpatches.Patch(facecolor=c, hatch=h, edgecolor="#333333", label=m)
               for m, c, h in zip(METHODS, COLORS, HATCHES)]
    ax.legend(handles=handles, fontsize=10, framealpha=0.9)

    path = OUT / "fig1_faa_bars.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


def plot_bwt_fm():
    x    = np.arange(len(METHODS))
    bwts = [ACC[m]["BWT"][0] for m in METHODS]
    bstd = [ACC[m]["BWT"][1] for m in METHODS]
    fms  = [ACC[m]["FM"][0]  for m in METHODS]
    fstd = [ACC[m]["FM"][1]  for m in METHODS]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    bars = ax.bar(x, bwts, 0.55, color=COLORS, hatch=HATCHES,
                  edgecolor="#333333", linewidth=0.9,
                  yerr=bstd, capsize=6,
                  error_kw={"elinewidth": 1.4, "ecolor": "#333333"})

    for bar, v in zip(bars, bwts):
        # Place label at mid-height of the bar, always inside
        ax.text(bar.get_x() + bar.get_width() / 2,
                v / 2,
                f"{v:+.2f}%",
                ha="center", va="center",
                fontsize=10, fontweight="bold",
                color="white")

    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, fontsize=12)
    ax.set_ylabel("BWT, %", fontsize=12)
                 # fontsize=12, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    bars = ax.bar(x, fms, 0.55, color=COLORS, hatch=HATCHES,
                  edgecolor="#333333", linewidth=0.9,
                  yerr=fstd, capsize=6,
                  error_kw={"elinewidth": 1.4, "ecolor": "#333333"})

    for bar, v, s in zip(bars, fms, fstd):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + s + 0.5, f"{v:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, fontsize=12)
    ax.set_ylabel("FM, %", fontsize=12)
                 # fontsize=12, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

                 # fontsize=13, y=1.01, fontweight="bold")
    fig.tight_layout()
    path = OUT / "fig2_bwt_fm.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {path}")


# Figure 3: Inference latency

def plot_inference_bars():
    # Exclude methods without measured latency
    inf_methods = [m for m in METHODS if INF[m]["ms_b1"] is not None]
    width = 0.5
    x = np.arange(len(inf_methods))
    ms_b1  = [INF[m]["ms_b1"]  for m in inf_methods]
    ms_b32 = [INF[m]["ms_b32"] for m in inf_methods]
    _colors  = [COLORS[METHODS.index(m)]  for m in inf_methods]
    _hatches = [HATCHES[METHODS.index(m)] for m in inf_methods]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ease_b1  = INF["EASE"]["ms_b1"]
    ease_b32 = INF["EASE"]["ms_b32"]

    for ax, vals, ease_ref, title in [
        (axes[0], ms_b1,  ease_b1,  "Batch = 1  (online / edge)"),
        (axes[1], ms_b32, ease_b32, "Batch = 32 (server)"),
    ]:
        bars = ax.bar(x, vals, width, color=_colors, hatch=_hatches,
                      edgecolor="#333333", linewidth=0.9)

        for bar, v, method in zip(bars, vals, inf_methods):
            # value label above bar
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v * 1.06, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
            # speedup vs EASE inside bar (only non-EASE methods)
            if method != "EASE" and ease_ref / v >= 2:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        v / 2, f"×{ease_ref/v:.0f}",
                        ha="center", va="center", fontsize=11,
                        color="white", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(inf_methods, fontsize=12)
        ax.set_ylabel("ms / image", fontsize=12)
        # ax.set_title(title, fontsize=12, pad=8)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3, which="both")

    handles = [mpatches.Patch(facecolor=_colors[i], hatch=_hatches[i],
                              edgecolor="#333333", label=inf_methods[i])
               for i in range(len(inf_methods))]
    axes[0].legend(handles=handles, fontsize=10, framealpha=0.9)

    # fig.suptitle("Inference Latency Comparison",
                 # fontsize=13, y=1.01, fontweight="bold")
    fig.tight_layout()
    path = OUT / "fig3_inference_bars.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {path}")


# Figure 4: Memory overhead (adapters + buffer)

def plot_params_memory():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    n_cil_raw = [INF[m]["n_cil"] for m in METHODS]
    n_cil_plot = [max(v, 1) for v in n_cil_raw]  # floor=1 so log scale works for FeCAM(0)
    bars = ax.bar(METHODS, n_cil_plot, color=COLORS, edgecolor="#333333",
                  linewidth=0.9, hatch=HATCHES)
    for bar, v in zip(bars, n_cil_raw):
        if v == 0:
            label = "0\n(NCM)"
        elif v >= 1_000_000:
            label = f"{v/1e6:.2f}M"
        else:
            label = f"{v:,}"
        ax.text(bar.get_x() + bar.get_width() / 2,
                max(bar.get_height(), 100) * 1.5, label,
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("CIL-specific parameters", fontsize=12)
    # ax.set_title("CIL Trainable Parameters\n(on top of frozen backbone)", fontsize=12, pad=8)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v/1e6:.1f}M" if v >= 1e6 else f"{int(v):,}"))
    ax.tick_params(axis="x", labelsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    adapter_mbs = [INF[m]["adapter_mb"] for m in METHODS]
    buffer_mbs  = [INF[m]["buf_mb"]     for m in METHODS]
    xi = np.arange(len(METHODS))

    ax.bar(xi, adapter_mbs, 0.5, label="Adapter/prompt weights (in-model)",
           color="#7BA7D4", edgecolor="#333333", linewidth=0.9)
    ax.bar(xi, buffer_mbs, 0.5, bottom=adapter_mbs, label="External buffer",
           color="#F0A500", edgecolor="#333333", linewidth=0.9, hatch="//")

    for i, (a, b) in enumerate(zip(adapter_mbs, buffer_mbs)):
        total = a + b
        label = f"{total:.2f} MB" if total > 0 else "0"
        ax.text(i, total + 0.3, label,
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(xi)
    ax.set_xticklabels(METHODS, fontsize=12)
    ax.set_ylabel("Memory, MB", fontsize=12)
    # ax.set_title("Extra Memory Overhead\n(adapters + external buffer)", fontsize=12, pad=8)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(a + b for a, b in zip(adapter_mbs, buffer_mbs)) * 1.30 + 2)

    path = OUT / "fig4_params_memory.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


# Figure 5: Training time

def plot_training_time():
    x     = np.arange(len(METHODS))
    means = [TRAIN_S[m][0] for m in METHODS]
    stds  = [TRAIN_S[m][1] for m in METHODS]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(x, means, 0.55, color=COLORS, edgecolor="#333333",
                  linewidth=0.9, hatch=HATCHES,
                  yerr=stds, capsize=6,
                  error_kw={"elinewidth": 1.4, "ecolor": "#333333"})

    for bar, m, s in zip(bars, means, stds):
        label = f"{m/60:.0f} min"
        ax.text(bar.get_x() + bar.get_width() / 2,
                m + s + 80, label,
                ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(METHODS, fontsize=12)
    ax.set_ylabel("Training time, seconds", fontsize=12)
                 # fontsize=13, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    path = OUT / "fig5_training_time.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


def plot_per_task_heatmap():
    data = np.array([PER_TASK[m] for m in HEATMAP_METHODS])   # (N_methods, 14)
    n_methods = len(HEATMAP_METHODS)

    fig, ax = plt.subplots(figsize=(14, max(4, n_methods * 0.55)))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)

    ax.set_xticks(np.arange(len(TASK_NAMES)))
    ax.set_xticklabels(TASK_NAMES, rotation=40, ha="right", fontsize=10)
    ax.set_yticks(np.arange(n_methods))
    ax.set_yticklabels(HEATMAP_LABELS, fontsize=10)

    for i in range(n_methods):
        for j in range(len(TASK_NAMES)):
            v = data[i, j]
            color = "white" if v < 35 or v > 80 else "#222222"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=7.5, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
    cbar.set_label("Accuracy, %", fontsize=10)

    # ax.set_title(
        # fontsize=12, pad=8)


    path = OUT / "fig6_pertask_heatmap.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {path}")


def plot_scatter_faa_bwt():
    fig, ax = plt.subplots(figsize=(7, 5))

    for method, color in zip(METHODS, COLORS):
        faa_m, faa_s = ACC[method]["FAA"]
        bwt_m, bwt_s = ACC[method]["BWT"]
        ax.errorbar(bwt_m, faa_m, xerr=bwt_s, yerr=faa_s,
                    fmt="o", color=color, markersize=12, capsize=5,
                    linewidth=1.5, label=method,
                    markeredgecolor="#333333", markeredgewidth=0.8)

    ax.axvline(0, color="#888888", lw=1.0, linestyle="--", alpha=0.6)
    ax.set_xlabel("BWT, %", fontsize=11)
    ax.set_ylabel("FAA, %", fontsize=11)
                 # fontsize=12, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, framealpha=0.9)

    path = OUT / "fig7_scatter_faa_bwt.png"
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"[OK] {path}")


if __name__ == "__main__":
    plot_faa_bars()
    plot_bwt_fm()
    plot_inference_bars()
    plot_params_memory()
    plot_training_time()
    plot_per_task_heatmap()
    plot_scatter_faa_bwt()
    print("\nDone. Files in reports/plots/  (DPI=300)")
