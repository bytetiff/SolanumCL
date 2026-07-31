
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT  = ROOT / "reports" / "icdm-2026"
OUT.mkdir(parents=True, exist_ok=True)

C_TASK      = "#F5F5F5"   # task stream boxes
C_BACKBONE  = "#D6E4F0"   # ConvNeXt (frozen)
C_HEAD      = "#FFF2CC"   # expanding head
C_BUFFER_B  = "#D5E8D4"   # buffer BUILD
C_BUFFER_R  = "#DAE8FC"   # buffer RECALL
C_LOSS      = "#FFE6CC"   # loss box
C_METRICS   = "#E1D5E7"   # R-matrix / metrics

BD_TASK     = "#555555"
BD_BACKBONE = "#2C6FA8"
BD_HEAD     = "#D6A520"
BD_BUILD    = "#3A7D44"
BD_RECALL   = "#2C6FA8"
BD_LOSS     = "#CC6600"
BD_METRICS  = "#6A3D7A"

ARR_DATA    = "#2C6FA8"   # data arrows (solid)
ARR_GRAD    = "#CC6600"   # gradient arrows (dashed)
ARR_REPLAY  = "#3A7D44"   # replay arrows (solid)
ARR_INTERN  = "#888888"   # internal buffer arrow

FONT = "Times New Roman"


def _box(ax, x, y, w, h, text,
         fc="#F5F5F5", ec="#555555", lw=1.2,
         fontsize=7.5, bold=False, valign="center", pad=0.06):
    """Draw a rounded rectangle with centred text."""
    style = f"round,pad={pad}"
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle=style, linewidth=lw,
                           facecolor=fc, edgecolor=ec, zorder=2)
    ax.add_patch(patch)
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va=valign,
            fontsize=fontsize, fontfamily=FONT,
            fontweight=weight, zorder=3,
            wrap=False)


def _arrow(ax, x0, y0, x1, y1,
           color=ARR_DATA, lw=1.4, style="->",
           dashed=False, label="", label_side="top"):
    """Draw an annotated arrow between two points."""
    linestyle = (0, (4, 3)) if dashed else "solid"
    ax.annotate("",
                xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle=style,
                    color=color,
                    lw=lw,
                    linestyle=linestyle,
                    connectionstyle="arc3,rad=0.0",
                ),
                zorder=4)
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        dy = 0.10 if label_side == "top" else -0.12
        dx = 0.0
        ax.text(mx + dx, my + dy, label,
                ha="center", va="bottom",
                fontsize=6.0, fontfamily=FONT,
                color=color, zorder=5,
                style="italic")


def _hline(ax, x0, x1, y, color="#cccccc", lw=0.8):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, zorder=1)


fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 7)
ax.axis("off")

ax.text(5.0, 6.75,
        "SGFR: Spectral-Geometric Feature Replay for Class-Incremental Learning",
        ha="center", va="center",
        fontsize=9.5, fontfamily=FONT, fontweight="bold", zorder=3)

COL1_X, COL1_W = 0.08, 1.90

# Column header
ax.text(COL1_X + COL1_W / 2, 6.40, "Task Stream",
        ha="center", va="center",
        fontsize=8, fontfamily=FONT, fontweight="bold")

TASKS = [
    ("$T_1$",  "Tomato",    "11 cls"),
    ("$T_2$",  "Potato",    "3 cls"),
    ("$T_3$",  "Pepper",    "3 cls"),
    ("$T_4$",  "Apple",     "4 cls"),
    ("$T_5$",  "Grape",     "7 cls"),
    ("$T_6$",  "Cassava",   "5 cls"),
    ("$T_7$",  "Mango",     "8 cls"),
    ("$T_8$",  "Cashew",    "4 cls"),
    ("$T_9$",  "Coffee",    "5 cls"),
    ("$T_{10}$", "Tea",     "4 cls"),
    ("$T_{11}$", "OtherBig","2 cls"),
    ("$T_{12}$", "Other",   "15 cls"),
    ("$T_{13}$", "Maize",   "6 cls"),
    ("$T_{14}$", "Sugarcane","11 cls"),
]

n_tasks   = len(TASKS)
t_top     = 6.10
t_bot     = 0.30
t_h       = (t_top - t_bot) / n_tasks - 0.04
t_gap     = (t_top - t_bot) / n_tasks

for i, (tid, name, ncls) in enumerate(TASKS):
    ty = t_top - (i + 1) * t_gap + 0.02
    _box(ax, COL1_X, ty, COL1_W, t_h,
         f"{tid}  {name}  ({ncls})",
         fc=C_TASK, ec=BD_TASK, lw=0.9, fontsize=6.2, pad=0.03)
    # sequential arrow between tasks (small)
    if i < n_tasks - 1:
        ax.annotate("", xy=(COL1_X + COL1_W / 2, ty - 0.01),
                    xytext=(COL1_X + COL1_W / 2, ty - t_gap + t_h + 0.01),
                    arrowprops=dict(arrowstyle="->", color="#aaaaaa",
                                   lw=0.7), zorder=3)

# "No task oracle" note
ax.text(COL1_X + COL1_W / 2, 0.12,
        "No task oracle at inference",
        ha="center", va="center",
        fontsize=5.8, fontfamily=FONT, color="#666666",
        style="italic")

COL2_X, COL2_W = 2.25, 4.10

ax.text(COL2_X + COL2_W / 2, 6.40, "Training Pipeline",
        ha="center", va="center",
        fontsize=8, fontfamily=FONT, fontweight="bold")

BB_Y, BB_H = 5.05, 0.90
_box(ax, COL2_X, BB_Y, COL2_W, BB_H,
     "ConvNeXt-Tiny   (ImageNet, frozen)\n"
     "$f(\\mathbf{x}) \\rightarrow \\mathbf{z} \\in \\mathbb{R}^{768}$",
     fc=C_BACKBONE, ec=BD_BACKBONE, lw=1.5,
     fontsize=8, bold=False, pad=0.06)

HD_Y, HD_H = 3.40, 1.30
_box(ax, COL2_X, HD_Y, COL2_W, HD_H,
     "Expanding Classifier Head\n"
     "$[C_1 \\,|\\, C_2 \\,|\\, \\cdots \\,|\\, C_t]$\n"
     "$T_1\\!:\\!11$ cls  $\\to$  $14$ cls"
     "  $\\cdots$  $\\to$  $88$ cls",
     fc=C_HEAD, ec=BD_HEAD, lw=1.5,
     fontsize=7.8, pad=0.06)

LS_Y, LS_H = 1.95, 1.10
_box(ax, COL2_X, LS_Y, COL2_W, LS_H,
     "$\\mathcal{L} = \\mathcal{L}_{\\mathrm{new}}(\\mathrm{masked\\ CE})"
     "+ \\lambda \\cdot \\mathcal{L}_{\\mathrm{replay}}$",
     fc=C_LOSS, ec=BD_LOSS, lw=1.5,
     fontsize=8.5, bold=True, pad=0.07)

MT_Y, MT_H = 0.40, 1.20
_box(ax, COL2_X, MT_Y, COL2_W, MT_H,
     "Evaluation  (no task oracle)\n"
     "R-matrix $R[i][t]$  "
     "$\\bullet$  FAA $\\uparrow$  "
     "$\\bullet$  BWT $\\uparrow$  "
     "$\\bullet$  FM $\\downarrow$",
     fc=C_METRICS, ec=BD_METRICS, lw=1.5,
     fontsize=7.8, pad=0.06)

COL3_X, COL3_W = 6.72, 3.22

ax.text(COL3_X + COL3_W / 2, 6.40, "SGFR Buffer",
        ha="center", va="center",
        fontsize=8, fontfamily=FONT, fontweight="bold")

# Subblock BUILD
BU_Y, BU_H = 3.55, 2.80
_box(ax, COL3_X, BU_Y, COL3_W, BU_H,
     "",
     fc=C_BUFFER_B, ec=BD_BUILD, lw=1.4, pad=0.05)

ax.text(COL3_X + COL3_W / 2, BU_Y + BU_H - 0.22,
        "BUILD",
        ha="center", va="center",
        fontsize=7.5, fontfamily=FONT, fontweight="bold",
        color=BD_BUILD)

build_lines = [
    "$V_k \\leftarrow \\mathrm{SVD}(Z_c)[:k^*]$",
    "$S_{\\mathrm{svd}}(\\mathbf{x}) = \\|V_k^\\top \\mathbf{x}\\|^2$",
    "$S_{\\mathrm{geom}}(\\mathbf{x}) = \\min_j \\|\\mathbf{x} - \\mathbf{e}_j\\|$",
    "$U(\\mathbf{x}) = \\alpha S_{\\mathrm{svd}} + (1\\!-\\!\\alpha) S_{\\mathrm{geom}}$",
    "greedy: $\\arg\\max U(\\mathbf{x})$,  budget $b$/cls",
]
for li, line in enumerate(build_lines):
    ax.text(COL3_X + 0.15, BU_Y + BU_H - 0.55 - li * 0.44,
            line,
            ha="left", va="center",
            fontsize=7.0, fontfamily=FONT, zorder=3)

# Subblock RECALL
RC_Y, RC_H = 0.40, 2.80
_box(ax, COL3_X, RC_Y, COL3_W, RC_H,
     "",
     fc=C_BUFFER_R, ec=BD_RECALL, lw=1.4, pad=0.05)

ax.text(COL3_X + COL3_W / 2, RC_Y + RC_H - 0.22,
        "RECALL  (task-balanced)",
        ha="center", va="center",
        fontsize=7.5, fontfamily=FONT, fontweight="bold",
        color=BD_RECALL)

# 3-level sampling tree
tree_x = COL3_X + COL3_W / 2
tree_top = RC_Y + RC_H - 0.52

# Level labels
ax.text(tree_x, tree_top, "Task   $P = 1/T$",
        ha="center", va="center", fontsize=6.8, fontfamily=FONT, zorder=3)
ax.text(tree_x - 0.55, tree_top - 0.55, "Class",
        ha="center", va="center", fontsize=6.8, fontfamily=FONT, zorder=3)
ax.text(tree_x + 0.55, tree_top - 0.55, "Class",
        ha="center", va="center", fontsize=6.8, fontfamily=FONT, zorder=3)
ax.text(tree_x - 0.90, tree_top - 1.10, "Exemplar",
        ha="center", va="center", fontsize=6.8, fontfamily=FONT, zorder=3)
ax.text(tree_x - 0.20, tree_top - 1.10, "Exemplar",
        ha="center", va="center", fontsize=6.8, fontfamily=FONT, zorder=3)
ax.text(tree_x + 0.55, tree_top - 1.10, "Exemplar",
        ha="center", va="center", fontsize=6.8, fontfamily=FONT, zorder=3)

# Tree edges
for dx in [-0.55, 0.55]:
    ax.plot([tree_x, tree_x + dx],
            [tree_top - 0.18, tree_top - 0.38],
            color=BD_RECALL, lw=0.9, zorder=3)
for dx_p, dx_c in [(-0.55, -0.90), (-0.55, -0.20), (0.55, 0.55)]:
    ax.plot([tree_x + dx_p, tree_x + dx_c],
            [tree_top - 0.72, tree_top - 0.92],
            color=BD_RECALL, lw=0.9, zorder=3)

ax.text(COL3_X + COL3_W / 2, RC_Y + 0.20,
        "Fixes task-size imbalance",
        ha="center", va="center",
        fontsize=6.5, fontfamily=FONT, color="#444444", style="italic")


_arrow(ax,
       COL1_X + COL1_W, (BB_Y + BB_Y + BB_H) / 2,
       COL2_X,           (BB_Y + BB_Y + BB_H) / 2,
       color=ARR_DATA, lw=1.5,
       label="$\\mathbf{x} \\in \\mathbb{R}^{B \\times 3 \\times 224 \\times 224}$",
       label_side="top")

_arrow(ax,
       COL2_X + COL2_W,   BB_Y + BB_H * 0.7,
       COL3_X,             BU_Y + BU_H * 0.85,
       color=ARR_DATA, lw=1.4,
       label="$Z_c \\in \\mathbb{R}^{N_c \\times 768}$",
       label_side="top")

_arrow(ax,
       COL2_X + COL2_W / 2, BB_Y,
       COL2_X + COL2_W / 2, HD_Y + HD_H,
       color=ARR_DATA, lw=1.5,
       label="$\\mathbf{z} \\in \\mathbb{R}^{B \\times 768}$",
       label_side="top")

_arrow(ax,
       COL3_X,             RC_Y + RC_H * 0.35,
       COL2_X + COL2_W,   LS_Y + LS_H * 0.4,
       color=ARR_REPLAY, lw=1.4,
       label="$(\\mathbf{z}_{rep},\\, y_{rep})$",
       label_side="top")

_arrow(ax,
       COL2_X + COL2_W / 2, HD_Y,
       COL2_X + COL2_W / 2, LS_Y + LS_H,
       color=ARR_DATA, lw=1.5,
       label="masked logits $\\ell$",
       label_side="top")

# Goes via the loss path continuation
_arrow(ax,
       COL2_X + COL2_W / 2, LS_Y,
       COL2_X + COL2_W / 2, MT_Y + MT_H,
       color=ARR_DATA, lw=1.5,
       label="softmax / 88 cls",
       label_side="top")

_arrow(ax,
       COL2_X + COL2_W * 0.82, LS_Y + LS_H,
       COL2_X + COL2_W * 0.82, HD_Y,
       color=ARR_GRAD, lw=1.3, dashed=True,
       label="$\\partial\\mathcal{L}/\\partial W_{\\mathrm{head}}$",
       label_side="top")

_arrow(ax,
       COL3_X + COL3_W / 2, BU_Y,
       COL3_X + COL3_W / 2, RC_Y + RC_H,
       color=ARR_INTERN, lw=1.1,
       label="$\\{\\mathbf{z}_i, y_i, u_i\\}$, $V_k$",
       label_side="top")

# Column separators
for xsep in [2.20, 6.65]:
    ax.plot([xsep, xsep], [0.25, 6.55],
            color="#cccccc", lw=0.8, linestyle="--", zorder=1)

leg_x, leg_y = 0.10, 0.08
handles = [
    mpatches.Patch(facecolor=ARR_DATA,   edgecolor=ARR_DATA,   label="Data / features"),
    mpatches.Patch(facecolor=ARR_GRAD,   edgecolor=ARR_GRAD,   label="Gradient (frozen backbone)"),
    mpatches.Patch(facecolor=ARR_REPLAY, edgecolor=ARR_REPLAY, label="Replay batch"),
]
ax.legend(handles=handles, loc="lower left",
          bbox_to_anchor=(0.0, -0.02),
          fontsize=6.2, framealpha=0.85,
          prop={"family": FONT, "size": 6.2})

# Save
path = OUT / "fig_algorithm.png"
fig.tight_layout(pad=0.3)
fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"[OK] {path}")
