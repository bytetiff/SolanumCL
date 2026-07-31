"""
plot_ablation_figures.py
Compact one-column SGFR ablation figure.
Output: reports/icdm-2026/figs/fig_ablation.png  (DPI=300)
"""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def load(param):
    path = ROOT / f"reports/ablation/ablation_{param}_summary.json"
    return json.loads(path.read_text())


k_star = load("k_star")
budget = load("budget")
lam = load("lambda_replay")
ratio = load("replay_ratio")

C_LINE = "#4878CF"
C_BASE = "#D65F5F"


def plot_sweep(ax, data, xlabel, title, xfmt=str, baseline_val=None):
    vals = sorted(data["values"].keys(), key=lambda x: float(x))
    xs = [float(v) for v in vals]
    means = [data["values"][v]["avg_acc"]["mean"] for v in vals]
    stds = [data["values"][v]["avg_acc"]["std"] for v in vals]

    ax.plot(xs, means, "o-", color=C_LINE, linewidth=1.55, markersize=4.2, zorder=4)
    ax.fill_between(
        xs,
        [m - s for m, s in zip(means, stds)],
        [m + s for m, s in zip(means, stds)],
        alpha=0.16,
        color=C_LINE,
        zorder=2,
    )

    if baseline_val is not None:
        bv = float(baseline_val)
        if bv in xs:
            idx = xs.index(bv)
            ax.plot(bv, means[idx], "o", color=C_BASE, markersize=5.8, zorder=5)
            ax.annotate(
                f"{means[idx]:.1f}",
                xy=(bv, means[idx] + stds[idx]),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=5.8,
                color="#222222",
                clip_on=False,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels([xfmt(v) for v in xs], fontsize=6.4)
    ax.set_ylabel("FAA (%)", fontsize=6.7)
    ax.set_xlabel(xlabel, fontsize=6.7, labelpad=1.5)
    ax.set_title(title, fontsize=7.5, fontweight="bold", pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.tick_params(axis="both", labelsize=6.4, length=2.5, pad=1.4)

    ymin = min(m - s for m, s in zip(means, stds))
    ymax = max(m + s for m, s in zip(means, stds))
    ax.set_ylim(max(0, ymin - 2.2), ymax + 2.1)
    xmin, xmax = min(xs), max(xs)
    xpad = max((xmax - xmin) * 0.06, 0.08)
    ax.set_xlim(xmin - xpad, xmax + xpad)


fig, axes = plt.subplots(2, 2, figsize=(3.55, 3.05), constrained_layout=True)
ax_kstar, ax_budget, ax_lam, ax_ratio = axes.ravel()

plot_sweep(
    ax_kstar,
    k_star,
    "SVD rank k*",
    "SVD rank k*",
    xfmt=lambda v: str(int(v)),
    baseline_val=k_star["baseline_value"],
)
plot_sweep(
    ax_budget,
    budget,
    "Exemplars / class",
    "Memory budget b",
    xfmt=lambda v: str(int(v)),
    baseline_val=budget["baseline_value"],
)
plot_sweep(
    ax_lam,
    lam,
    r"$\lambda$ replay weight",
    r"Replay weight $\lambda$",
    xfmt=lambda v: str(v),
    baseline_val=lam["baseline_value"],
)
plot_sweep(
    ax_ratio,
    ratio,
    "Replay ratio",
    "Replay ratio",
    xfmt=lambda v: str(v),
    baseline_val=ratio["baseline_value"],
)

out = ROOT / "reports/icdm-2026/figs/fig_ablation.png"
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Saved: {out}")
