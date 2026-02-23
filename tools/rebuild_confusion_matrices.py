"""
Пересоздаёт все confusion matrices с исправленным кодом.

Исправляет проблему: матрицы строились по присутствующим классам,
а не по всем 15 классам Unified Label Space. Это приводило к неправильным
подписям осей.
"""

import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
from src.models import create_model
from src.evaluators import Evaluator


def load_model(checkpoint_path: str, num_classes: int, device: str):
    model = create_model(num_classes=num_classes, pretrained=False, device=device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def get_test_loader(dataset, batch_size=32):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def main():
    print("=" * 70)
    print("REBUILDING ALL CONFUSION MATRICES (FIXED)")
    print("=" * 70)

    device = "xpu" if torch.xpu.is_available() else "cpu"
    print(f"[OK] Device: {device}")

    # Label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path("checkpoints/stage1/label_encoder.json"))
    num_classes = label_encoder.num_classes
    class_names = list(label_encoder.idx_to_class.values())
    print(f"[OK] Classes: {num_classes} -> {class_names}")

    test_transform = create_transforms(image_size=224, is_training=False)

    # =========================================================================
    # Stage 1: PlantVillage
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 1 - PlantVillage")
    print("=" * 70)

    pv_full = TomatoDataset(
        root_dir=Path("src/data/raw/plantvillage"),
        label_encoder=label_encoder,
        transform=test_transform
    )
    _, _, pv_test = train_val_test_split(pv_full, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    pv_loader = get_test_loader(pv_test)

    model = load_model("checkpoints/stage1/stage1_plantvillage_best.pth", num_classes, device)
    evaluator = Evaluator(model, device=device, class_names=class_names)
    save_dir = Path("reports/confusion_matrices/stage1")
    evaluator.evaluate_and_save(pv_loader, save_dir=save_dir, dataset_name="plantvillage_test")
    print("[OK] Stage 1 PlantVillage done")

    # =========================================================================
    # Stage 2: PlantDoc-only
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 2 - PlantDoc-only -> PlantDoc test")
    print("=" * 70)

    pd_test = TomatoDataset(
        root_dir=Path("src/data/raw/plantdoc/test"),
        label_encoder=label_encoder,
        transform=test_transform
    )
    pd_loader = get_test_loader(pd_test)

    model = load_model("checkpoints/stage2/stage2_plantdoc_best.pth", num_classes, device)
    evaluator = Evaluator(model, device=device, class_names=class_names)
    save_dir = Path("reports/confusion_matrices/stage2")
    evaluator.evaluate_and_save(pd_loader, save_dir=save_dir, dataset_name="plantdoc_test")
    print("[OK] Stage 2 PlantDoc done")

    print("\n" + "=" * 70)
    print("STAGE 2 - PlantDoc-only -> PlantVillage test")
    print("=" * 70)
    evaluator_pv = Evaluator(model, device=device, class_names=class_names)
    save_dir = Path("reports/confusion_matrices/stage2_plantvillage")
    evaluator_pv.evaluate_and_save(pv_loader, save_dir=save_dir, dataset_name="plantvillage_test")
    print("[OK] Stage 2 on PlantVillage done")

    # =========================================================================
    # Stage 2b: Combined (PV + PD)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 2b - Combined -> PlantVillage test")
    print("=" * 70)

    model = load_model("checkpoints/stage2_combined/stage2_combined_best.pth", num_classes, device)
    evaluator = Evaluator(model, device=device, class_names=class_names)

    save_dir = Path("reports/confusion_matrices/stage2_combined_separate")
    evaluator.evaluate_and_save(pv_loader, save_dir=save_dir, dataset_name="plantvillage_test")

    print("\n" + "=" * 70)
    print("STAGE 2b - Combined -> PlantDoc test")
    print("=" * 70)
    evaluator.evaluate_and_save(pd_loader, save_dir=save_dir, dataset_name="plantdoc_test")
    print("[OK] Stage 2b Combined done")

    # =========================================================================
    # Stage 3: TomatoVillage-only
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 3 - TV-only -> TomatoVillage test")
    print("=" * 70)

    tv_test = TomatoDataset(
        root_dir=Path("src/data/raw/tomato-village/test"),
        label_encoder=label_encoder,
        transform=test_transform
    )
    tv_loader = get_test_loader(tv_test)

    model = load_model("checkpoints/stage3/stage3_tomatovillage_best.pth", num_classes, device)
    evaluator = Evaluator(model, device=device, class_names=class_names)
    save_dir = Path("reports/confusion_matrices/stage3_separate")

    evaluator.evaluate_and_save(tv_loader, save_dir=save_dir, dataset_name="tomatovillage_test")

    print("\n" + "=" * 70)
    print("STAGE 3 - TV-only -> PlantDoc test")
    print("=" * 70)
    evaluator.evaluate_and_save(pd_loader, save_dir=save_dir, dataset_name="plantdoc_test")

    print("\n" + "=" * 70)
    print("STAGE 3 - TV-only -> PlantVillage test")
    print("=" * 70)
    evaluator.evaluate_and_save(pv_loader, save_dir=save_dir, dataset_name="plantvillage_test")
    print("[OK] Stage 3 TV-only done")

    # =========================================================================
    # Stage 3: Combined
    # =========================================================================
    print("\n" + "=" * 70)
    print("STAGE 3 Combined -> all three test sets")
    print("=" * 70)

    model = load_model("checkpoints/stage3_combined/stage3_combined_best.pth", num_classes, device)
    evaluator = Evaluator(model, device=device, class_names=class_names)
    save_dir = Path("reports/confusion_matrices/stage3_combined_separate")

    evaluator.evaluate_and_save(pv_loader, save_dir=save_dir, dataset_name="plantvillage_test")
    evaluator.evaluate_and_save(pd_loader, save_dir=save_dir, dataset_name="plantdoc_test")
    evaluator.evaluate_and_save(tv_loader, save_dir=save_dir, dataset_name="tomatovillage_test")
    print("[OK] Stage 3 Combined done")

    print("\n" + "=" * 70)
    print("ALL CONFUSION MATRICES REBUILT SUCCESSFULLY")
    print("=" * 70)
    print("Fixed: matrices now use all 15 Unified Label Space classes")
    print("Fixed: axis labels are now correct (no offset from missing classes)")
    print("Fixed: NaN from division by zero for absent classes is handled")


if __name__ == "__main__":
    main()
