
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent

SAMPLES = [
    {
        "task": "T0",
        "path": ROOT / "src/data/raw/plantvillage/Tomato_Late_blight"
                     / "0003faa8-4b27-4c65-bf42-6d9e352ca1a5___RS_Late.B 4946.JPG",
        "color": "#4C72B0",
    },
    {
        "task": "T1",
        "path": ROOT / "src/data/raw/plantdoc/train/Tomato leaf late blight"
                     / "118A_Tom_Late.jpg",
        "color": "#DD8452",
    },
    {
        "task": "T2",
        "path": ROOT / "src/data/raw/Tomato-Village/train/Late_blight"
                     / "IMG20220323105521.jpg",
        "color": "#55A868",
    },
]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(5.83, 2.2))
    fig.patch.set_facecolor("white")

    for ax, sample in zip(axes, SAMPLES):
        img = Image.open(sample["path"]).convert("RGB")

        w, h = img.size
        side = min(w, h)
        img = img.crop(((w - side) // 2, (h - side) // 2,
                        (w + side) // 2, (h + side) // 2))
        img = img.resize((300, 300), Image.LANCZOS)

        ax.imshow(img)
        ax.axis("off")

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(sample["color"])
            spine.set_linewidth(2.5)

        ax.set_title(sample["task"], fontsize=11, fontweight="bold",
                     color=sample["color"], pad=5)

    plt.tight_layout(pad=0.5)
    out = ROOT / "reports/plots/fig_dataset_examples.png"
    plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
