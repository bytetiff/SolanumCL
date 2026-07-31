from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "reports" / "sgfr-bwt-analysis" / "figures_dataset_splits"


@dataclass(frozen=True)
class DatasetScheme:
    name: str
    classes: str
    class_count: str
    tasks: str
    task_shape: str
    split: str
    split_detail: str
    task_blocks: int
    train_frac: float
    val_frac: float
    test_frac: float
    accent: str


SCHEMES = [
    DatasetScheme(
        name="CIFAR-100",
        classes="100 classes",
        class_count="100",
        tasks="10 tasks",
        task_shape="10 x 10 classes",
        split="official train/test",
        split_detail="50k / 10k",
        task_blocks=10,
        train_frac=0.833,
        val_frac=0.0,
        test_frac=0.167,
        accent="#376772",
    ),
    DatasetScheme(
        name="LeafNet",
        classes="folder classes",
        class_count="var.",
        tasks="14 tasks",
        task_shape="semantic groups",
        split="stratified per class",
        split_detail="80 / 10 / 10",
        task_blocks=14,
        train_frac=0.80,
        val_frac=0.10,
        test_frac=0.10,
        accent="#6A5D7B",
    ),
    DatasetScheme(
        name="CUB-200-2011",
        classes="200 classes",
        class_count="200",
        tasks="10 tasks",
        task_shape="10 x 20 classes",
        split="official train/test",
        split_detail="5,994 / 5,794",
        task_blocks=10,
        train_frac=5994 / 11788,
        val_frac=0.0,
        test_frac=5794 / 11788,
        accent="#A93B40",
    ),
    DatasetScheme(
        name="Stanford Cars",
        classes="196 classes",
        class_count="196",
        tasks="14 tasks",
        task_shape="14 x 14 classes",
        split="internal stratified",
        split_detail="5,685 / 2,459",
        task_blocks=14,
        train_frac=5685 / 8144,
        val_frac=0.0,
        test_frac=2459 / 8144,
        accent="#2C8AA7",
    ),
]

TRAIN_COLOR = "#2F6F73"
VAL_COLOR = "#E6A23C"
TEST_COLOR = "#984447"
CARD_EDGE = "#D0D5DD"
TEXT = "#1D2939"
MUTED = "#667085"
BG = "#F7F8FA"


def slugify(name: str) -> str:
    return name.lower().replace("-2011", "").replace("-", "_").replace(" ", "_")


def rounded_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str,
    edgecolor: str = "none",
    radius: float = 0.02,
    alpha: float = 1.0,
) -> FancyBboxPatch:
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.1 if edgecolor != "none" else 0,
        alpha=alpha,
    )
    ax.add_patch(box)
    return box


def draw_arrow(ax: plt.Axes, x0: float, x1: float, y: float) -> None:
    arrow = FancyArrowPatch(
        (x0, y),
        (x1, y),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color="#98A2B3",
        shrinkA=5,
        shrinkB=5,
    )
    ax.add_patch(arrow)


def draw_task_tiles(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    count: int,
    color: str,
) -> None:
    gap = width * 0.012
    tile_w = (width - gap * (count - 1)) / count
    for idx in range(count):
        rounded_box(
            ax,
            (x + idx * (tile_w + gap), y),
            tile_w,
            height,
            facecolor=color,
            radius=0.008,
            alpha=0.95,
        )


def draw_split_bar(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    scheme: DatasetScheme,
) -> None:
    segments = [
        ("train", scheme.train_frac, TRAIN_COLOR),
        ("val", scheme.val_frac, VAL_COLOR),
        ("test", scheme.test_frac, TEST_COLOR),
    ]
    cursor = x
    for label, frac, color in segments:
        if frac <= 0:
            continue
        seg_w = width * frac
        rounded_box(
            ax,
            (cursor, y),
            max(seg_w - 0.002, 0.001),
            height,
            facecolor=color,
            radius=0.01,
        )
        if frac >= 0.14:
            ax.text(
                cursor + seg_w / 2,
                y + height / 2,
                f"{label} {frac * 100:.0f}%",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white",
                fontweight="bold",
            )
        cursor += seg_w


def draw_scheme_card(ax: plt.Axes, scheme: DatasetScheme, x: float, y: float, w: float, h: float) -> None:
    rounded_box(ax, (x, y), w, h, facecolor="white", edgecolor=CARD_EDGE, radius=0.025)
    ax.add_patch(Rectangle((x, y + h - 0.03), w, 0.03, facecolor=scheme.accent, edgecolor="none"))

    ax.text(x + 0.03 * w, y + h - 0.13 * h, scheme.name, ha="left", va="top", fontsize=15, fontweight="bold", color=TEXT)
    ax.text(x + 0.03 * w, y + h - 0.24 * h, scheme.classes, ha="left", va="top", fontsize=10, color=MUTED)

    col1_x = x + 0.04 * w
    col2_x = x + 0.37 * w
    col3_x = x + 0.70 * w
    mid_y = y + 0.45 * h

    rounded_box(ax, (col1_x, mid_y), 0.22 * w, 0.20 * h, facecolor="#F2F4F7", radius=0.02)
    ax.text(col1_x + 0.11 * w, mid_y + 0.125 * h, "classes", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.text(col1_x + 0.11 * w, mid_y + 0.065 * h, scheme.class_count, ha="center", va="center", fontsize=18, fontweight="bold", color=TEXT)

    draw_arrow(ax, col1_x + 0.225 * w, col2_x - 0.025 * w, mid_y + 0.10 * h)

    rounded_box(ax, (col2_x, mid_y), 0.25 * w, 0.20 * h, facecolor="#F2F4F7", radius=0.02)
    ax.text(col2_x + 0.125 * w, mid_y + 0.125 * h, scheme.tasks, ha="center", va="center", fontsize=10, fontweight="bold", color=TEXT)
    ax.text(col2_x + 0.125 * w, mid_y + 0.065 * h, scheme.task_shape, ha="center", va="center", fontsize=8.6, color=MUTED)

    draw_arrow(ax, col2_x + 0.255 * w, col3_x - 0.025 * w, mid_y + 0.10 * h)

    rounded_box(ax, (col3_x, mid_y), 0.26 * w, 0.20 * h, facecolor="#F2F4F7", radius=0.02)
    ax.text(col3_x + 0.13 * w, mid_y + 0.125 * h, "split", ha="center", va="center", fontsize=8.5, color=MUTED)
    ax.text(col3_x + 0.13 * w, mid_y + 0.065 * h, scheme.split_detail, ha="center", va="center", fontsize=12.5, fontweight="bold", color=TEXT)

    ax.text(x + 0.04 * w, y + 0.31 * h, "task blocks", ha="left", va="center", fontsize=8.5, color=MUTED, fontweight="bold")
    draw_task_tiles(ax, x + 0.20 * w, y + 0.265 * h, 0.74 * w, 0.075 * h, scheme.task_blocks, scheme.accent)

    ax.text(x + 0.04 * w, y + 0.155 * h, scheme.split, ha="left", va="center", fontsize=8.5, color=MUTED, fontweight="bold")
    draw_split_bar(ax, x + 0.31 * w, y + 0.115 * h, 0.63 * w, 0.08 * h, scheme)


def legend_handles() -> list[Patch]:
    return [
        Patch(facecolor=TRAIN_COLOR, label="train"),
        Patch(facecolor=VAL_COLOR, label="val"),
        Patch(facecolor=TEST_COLOR, label="test"),
    ]


def plot_combined(output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "savefig.facecolor": "white"})

    fig, ax = plt.subplots(figsize=(13.2, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor(BG)

    ax.text(0.035, 0.965, "Dataset split schemes", ha="left", va="top", fontsize=22, fontweight="bold", color=TEXT)
    ax.text(0.035, 0.92, "Compact view: class pool -> incremental tasks -> train/test split.", ha="left", va="top", fontsize=11, color=MUTED)

    positions = [
        (0.035, 0.53, 0.45, 0.32),
        (0.515, 0.53, 0.45, 0.32),
        (0.035, 0.14, 0.45, 0.32),
        (0.515, 0.14, 0.45, 0.32),
    ]
    for scheme, pos in zip(SCHEMES, positions):
        draw_scheme_card(ax, scheme, *pos)

    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.03),
        fontsize=10,
    )
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    png_path = output_dir / "dataset_split_schemes.png"
    svg_path = output_dir / "dataset_split_schemes.svg"
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def plot_single(scheme: DatasetScheme, output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "savefig.facecolor": "white"})

    fig, ax = plt.subplots(figsize=(10.6, 3.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    draw_scheme_card(ax, scheme, 0.03, 0.10, 0.94, 0.78)
    fig.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.02),
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    stem = f"dataset_split_{slugify(scheme.name)}"
    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=260, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def plot(output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[Path]:
    paths: list[Path] = []
    paths.extend(plot_combined(output_dir))
    for scheme in SCHEMES:
        paths.extend(plot_single(scheme, output_dir))
    return paths


def main() -> None:
    for path in plot():
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
