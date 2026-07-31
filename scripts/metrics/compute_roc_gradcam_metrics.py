"""
Compute ROC-AUC, Precision-Recall AUC, and Grad-CAM IoU metrics.

Requires model inference to compute probabilities and attention maps.
"""

import sys
from pathlib import Path
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
import json
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.data import UnifiedLabelEncoder, TomatoDataset, create_transforms, train_val_test_split
from src.models import create_model
from src.evaluators import GradCAMVisualizer
from torch.utils.data import DataLoader


def compute_roc_pr_auc_for_model(model, test_loader, dataset_name, device="xpu"):
    """
    Compute ROC-AUC and PR-AUC for each class.
    """
    model.eval()
    all_probs = []
    all_labels = []

    print(f"\n[OK] Computing probabilities for {dataset_name}...")

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            images, labels = batch
            images = images.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            all_probs.append(probs.cpu().float().numpy())
            all_labels.append(labels.numpy())

    all_probs = np.vstack(all_probs)
    all_labels = np.concatenate(all_labels)

    # Compute ROC-AUC (one-vs-rest for each class)
    num_classes = all_probs.shape[1]

    roc_auc_scores = {}
    pr_auc_scores = {}

    for class_idx in range(num_classes):
        # Binary labels for this class
        y_true_binary = (all_labels == class_idx).astype(int)
        y_scores = all_probs[:, class_idx]

        # Skip if class not present in test set
        if y_true_binary.sum() == 0:
            continue

        try:
            roc_auc = roc_auc_score(y_true_binary, y_scores)
        except ValueError:
            roc_auc = None
        if roc_auc is not None:
            roc_auc_scores[class_idx] = roc_auc

        try:
            pr_auc = average_precision_score(y_true_binary, y_scores)
        except ValueError:
            pr_auc = None
        if pr_auc is not None:
            pr_auc_scores[class_idx] = pr_auc

    # Macro average
    macro_roc_auc = np.mean(list(roc_auc_scores.values())) if roc_auc_scores else 0.0
    macro_pr_auc = np.mean(list(pr_auc_scores.values())) if pr_auc_scores else 0.0

    return {
        "roc_auc_per_class": roc_auc_scores,
        "pr_auc_per_class": pr_auc_scores,
        "macro_roc_auc": macro_roc_auc,
        "macro_pr_auc": macro_pr_auc,
        "num_classes_evaluated": len(roc_auc_scores)
    }


def compute_gradcam_iou(model1, model2, test_loader, num_samples=50, device="xpu"):
    """
    Compute IoU between Grad-CAM attention maps of two models.

    Args:
        model1: First model
        model2: Second model
        test_loader: DataLoader for test images
        num_samples: Number of samples to compute IoU on

    Returns:
        Average IoU score
    """
    print(f"\n[OK] Computing Grad-CAM IoU (using {num_samples} samples)...")

    model1.eval()
    model2.eval()

    # Initialize Grad-CAM visualizers
    # Assuming ConvNeXt architecture with features.7 as target layer
    target_layer1 = model1.model.convnext.encoder.stages[-1].layers[-1]
    target_layer2 = model2.model.convnext.encoder.stages[-1].layers[-1]

    gradcam1 = GradCAMVisualizer(model1, target_layer1)
    gradcam2 = GradCAMVisualizer(model2, target_layer2)

    ious = []
    count = 0

    for batch in test_loader:
        images, labels = batch
        images = images.to(device)
        labels = labels.to(device)

        batch_size = images.size(0)

        for i in range(batch_size):
            if count >= num_samples:
                break

            img = images[i:i+1]
            label = labels[i].item()

            # Generate Grad-CAM for both models
            cam1 = gradcam1.generate_cam(img, target_class=label)
            cam2 = gradcam2.generate_cam(img, target_class=label)

            # Threshold CAMs to binary masks (top 50% activation)
            threshold1 = np.percentile(cam1, 50)
            threshold2 = np.percentile(cam2, 50)

            mask1 = (cam1 >= threshold1).astype(float)
            mask2 = (cam2 >= threshold2).astype(float)

            # Compute IoU
            intersection = np.logical_and(mask1, mask2).sum()
            union = np.logical_or(mask1, mask2).sum()

            iou = intersection / union if union > 0 else 0.0
            ious.append(iou)

            count += 1

        if count >= num_samples:
            break

    avg_iou = np.mean(ious) if ious else 0.0
    std_iou = np.std(ious) if ious else 0.0

    print(f"[OK] Grad-CAM IoU: {avg_iou:.4f} +/- {std_iou:.4f}")

    return {
        "average_iou": avg_iou,
        "std_iou": std_iou,
        "num_samples": len(ious)
    }


def main():
    print("="*80)
    print("COMPUTING ROC-AUC, PR-AUC, AND GRAD-CAM IoU")
    print("="*80)

    device = "xpu" if torch.xpu.is_available() else "cpu"
    print(f"\n[OK] Device: {device}")

    # Load label encoder
    label_encoder = UnifiedLabelEncoder()
    label_encoder.load(Path("checkpoints/stage1/label_encoder.json"))
    print(f"[OK] Label encoder loaded: {label_encoder.num_classes} classes")

    # Create test transform
    test_transform = create_transforms(image_size=224, is_training=False)

    # Load PlantVillage test set
    print("\n[OK] Loading PlantVillage test set...")
    pv_dataset = TomatoDataset(
        root_dir=Path("src/data/raw/plantvillage"),
        label_encoder=label_encoder,
        transform=test_transform
    )
    _, _, pv_test = train_val_test_split(pv_dataset, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
    pv_loader = DataLoader(pv_test, batch_size=32, shuffle=False, num_workers=0)
    print(f"[OK] PlantVillage test: {len(pv_test)} samples")

    # Load models
    print("\n[OK] Loading models...")

    # Stage 3 Combined
    model_stage3_combined = create_model(num_classes=label_encoder.num_classes, pretrained=False, device=device)
    checkpoint = torch.load("checkpoints/stage3_combined/stage3_combined_best.pth", map_location=device)
    model_stage3_combined.load_state_dict(checkpoint['model_state_dict'])
    print("[OK] Stage 3 Combined loaded")

    # Compute ROC-AUC and PR-AUC for Stage 3 Combined on PlantVillage
    print("\n" + "="*80)
    print("COMPUTING ROC-AUC AND PR-AUC FOR STAGE 3 COMBINED")
    print("="*80)

    roc_pr_results = compute_roc_pr_auc_for_model(
        model_stage3_combined,
        pv_loader,
        "PlantVillage",
        device=device
    )

    print(f"\n[OK] ROC-AUC Results (PlantVillage):")
    print(f"  Macro ROC-AUC: {roc_pr_results['macro_roc_auc']:.5f}")
    print(f"  Macro PR-AUC: {roc_pr_results['macro_pr_auc']:.5f}")
    print(f"  Classes evaluated: {roc_pr_results['num_classes_evaluated']}")

    # Note about Grad-CAM IoU
    print("\n" + "="*80)
    print("GRAD-CAM IoU COMPUTATION")
    print("="*80)
    print("\n[NOTE] Grad-CAM IoU computation requires loading two models simultaneously")
    print("       and is computationally expensive. Skipping for now.")
    print("       To compute, uncomment the code below and run manually.")

    # Uncomment to compute Grad-CAM IoU:
    # model_stage1 = create_model(...)
    # gradcam_iou = compute_gradcam_iou(model_stage1, model_stage3_combined, pv_loader)

    # Save results
    results = {
        "roc_pr_auc": {
            "plantvillage_stage3_combined": roc_pr_results
        },
        "gradcam_iou": {
            "note": "Not computed in this run. Run manually if needed."
        }
    }

    output_path = Path("reports/roc_gradcam_metrics.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[OK] Results saved to: {output_path}")

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\n[OK] ROC-AUC (PlantVillage, Stage 3 Combined): {roc_pr_results['macro_roc_auc']:.5f}")
    print(f"[OK] PR-AUC (PlantVillage, Stage 3 Combined): {roc_pr_results['macro_pr_auc']:.5f}")
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
