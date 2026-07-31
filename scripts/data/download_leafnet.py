
import os
import re
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "src" / "data" / "raw" / "leafnet"


def extract_class(file_name: str, caption: str) -> str:
    m = re.match(
        r"a image of (\w+) (?:leaves?|plant) diseased by (.+?) with\b",
        caption, re.IGNORECASE,
    )
    if m:
        crop = m.group(1).strip()
        disease = "_".join(m.group(2).strip().split()).title()
        return f"{crop}__{disease}"

    m = re.match(r"a image of (.+?)(?:\s+(?:leaves?|plant|with)\b)", caption, re.IGNORECASE)
    if m:
        phrase = m.group(1).strip()
        words = phrase.split()
        crop = words[0]
        disease = "_".join(words[1:]).title() if len(words) > 1 else "Healthy"
        return f"{crop}__{disease}"

    # Fallback
    m2 = re.match(r"a image of (\w+)\s+(\w+)", caption)
    if m2:
        return f"{m2.group(1)}__{m2.group(2).title()}"

    return "Unknown__Unknown"


def main():
    from datasets import load_dataset
    from PIL import Image
    import io

    print("Loading LeafNet (streaming)...")
    ds = load_dataset("enalis/LeafNet", split="train", streaming=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    errors = 0

    for i, item in enumerate(ds):
        try:
            cls = extract_class(item["file_name"], item["caption"])
            class_dir = OUT_DIR / cls
            class_dir.mkdir(exist_ok=True)

            img = item["image"]
            if not isinstance(img, Image.Image):
                img = Image.open(io.BytesIO(img["bytes"]))

            out_path = class_dir / f"{i:06d}.jpg"
            img.convert("RGB").save(out_path, "JPEG", quality=95)
            counts[cls] += 1

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"  [ERR] {i}: {e}")

        if (i + 1) % 5000 == 0:
            print(f"  {i+1:>7} images saved, {len(counts)} classes, {errors} errors")

    print(f"\nDone: {sum(counts.values())} images, {len(counts)} classes, {errors} errors")
    print("\nImages per crop:")
    crop_totals = Counter()
    for cls, n in counts.items():
        crop = cls.split("__")[0]
        crop_totals[crop] += n
    for crop, n in crop_totals.most_common():
        print(f"  {crop}: {n}")

    print("\nImages per class (top 20):")
    for cls, n in counts.most_common(20):
        print(f"  {cls}: {n}")


if __name__ == "__main__":
    main()
