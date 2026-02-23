# Scientific Results Tables: Continual Learning for Tomato Disease Classification

## Table 1: Performance Metrics Across Training Stages on PlantVillage Test Set

| Stage | Training Dataset | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|-------|------------------|----------|-------------------|----------------|------------|---------------|
| 1 | PlantVillage | 0.99626 | 0.99602 | 0.99674 | 0.99626 | 0.99614 |
| 2 PlantDoc-only | PlantDoc | 0.95434 | 0.95269 | 0.96022 | 0.95232 | 0.95474 |
| 2 Combined | PlantVillage + PlantDoc | 0.99751 | 0.99763 | 0.99760 | 0.99760 | 0.99750 |
| 3 TomatoVillage-only | TomatoVillage | 0.99170 | 0.89758 | 0.90107 | 0.89911 | 0.99216 |
| 3 Combined | PV + PD + TV | 0.99917 | 0.99919 | 0.99923 | 0.99921 | 0.99917 |

*n = 2,409 test samples. PV = PlantVillage, PD = PlantDoc, TV = TomatoVillage.*

---

## Table 2: Performance Metrics Across Training Stages on PlantDoc Test Set

| Stage | Training Dataset | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|-------|------------------|----------|-------------------|----------------|------------|---------------|
| 2 PlantDoc-only | PlantDoc | 0.51470 | 0.55250 | 0.40955 | 0.46696 | 0.58676 |
| 2 Combined | PlantVillage + PlantDoc | 0.83824 | 0.86952 | 0.84201 | 0.83740 | 0.84150 |
| 3 TomatoVillage-only | TomatoVillage | 0.55882 | 0.60795 | 0.44177 | 0.45367 | 0.58934 |
| 3 Combined | PV + PD + TV | 0.95588 | 0.94881 | 0.95104 | 0.94872 | 0.95596 |

*n = 68 test samples. PV = PlantVillage, PD = PlantDoc, TV = TomatoVillage.*

---

## Table 3: Performance Metrics Across Training Stages on TomatoVillage Test Set

| Stage | Training Dataset | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|-------|------------------|----------|-------------------|----------------|------------|---------------|
| 3 TomatoVillage-only | TomatoVillage | 0.64859 | 0.46402 | 0.34326 | 0.38092 | 0.73651 |
| 3 Combined | PV + PD + TV | 0.97397 | 0.98006 | 0.95509 | 0.96631 | 0.97342 |

*n = 461 test samples. PV = PlantVillage, PD = PlantDoc, TV = TomatoVillage.*

---

## Table 4: Consolidated Performance Metrics by Dataset and Training Stage

### A. Test Accuracy

| Stage | Training Dataset | PlantVillage | PlantDoc | TomatoVillage |
|-------|------------------|--------------|----------|---------------|
| 1 | PlantVillage | 0.99626 | - | - |
| 2 PlantDoc-only | PlantDoc | 0.95434 | 0.51470 | - |
| 2 Combined | PV + PD | 0.99751 | 0.83824 | - |
| 3 TomatoVillage-only | TomatoVillage | 0.99170 | 0.55882 | 0.64859 |
| 3 Combined | PV + PD + TV | 0.99917 | 0.95588 | 0.97397 |

### B. F1-score (macro)

| Stage | Training Dataset | PlantVillage | PlantDoc | TomatoVillage |
|-------|------------------|--------------|----------|---------------|
| 1 | PlantVillage | 0.99626 | - | - |
| 2 PlantDoc-only | PlantDoc | 0.95232 | 0.46696 | - |
| 2 Combined | PV + PD | 0.99760 | 0.83740 | - |
| 3 TomatoVillage-only | TomatoVillage | 0.89911 | 0.45367 | 0.38092 |
| 3 Combined | PV + PD + TV | 0.99921 | 0.94872 | 0.96631 |

### C. F1-score (weighted)

| Stage | Training Dataset | PlantVillage | PlantDoc | TomatoVillage |
|-------|------------------|--------------|----------|---------------|
| 1 | PlantVillage | 0.99614 | - | - |
| 2 PlantDoc-only | PlantDoc | 0.95474 | 0.58676 | - |
| 2 Combined | PV + PD | 0.99750 | 0.84150 | - |
| 3 TomatoVillage-only | TomatoVillage | 0.99216 | 0.58934 | 0.73651 |
| 3 Combined | PV + PD + TV | 0.99917 | 0.95596 | 0.97342 |

*PV = PlantVillage (n=2,409), PD = PlantDoc (n=68), TV = TomatoVillage (n=461).*

---

## Table 5: Catastrophic Forgetting Analysis

| Dataset | Metric | Stage 2 Combined | Stage 3 TV-only | Absolute Change | Relative Change (%) |
|---------|--------|------------------|-----------------|-----------------|---------------------|
| PlantVillage | Accuracy | 0.99751 | 0.99170 | -0.00581 | -0.58 |
| PlantVillage | F1 (macro) | 0.99760 | 0.89911 | -0.09849 | -9.87 |
| PlantDoc | Accuracy | 0.83824 | 0.55882 | -0.27942 | -33.33 |
| PlantDoc | F1 (macro) | 0.83740 | 0.45367 | -0.38373 | -45.83 |

*Comparison between Stage 2 Combined (trained on PlantVillage + PlantDoc) and Stage 3 TomatoVillage-only (trained only on TomatoVillage), demonstrating performance degradation on previously learned tasks. TV = TomatoVillage.*

---

## Table 6: Replay-Based Continual Learning Effectiveness

| Dataset | Metric | Stage 3 TV-only | Stage 3 Combined | Absolute Gain | Relative Gain (%) |
|---------|--------|-----------------|------------------|---------------|-------------------|
| PlantVillage | Accuracy | 0.99170 | 0.99917 | +0.00747 | +0.75 |
| PlantVillage | F1 (macro) | 0.89911 | 0.99921 | +0.10010 | +11.13 |
| PlantDoc | Accuracy | 0.55882 | 0.95588 | +0.39706 | +71.04 |
| PlantDoc | F1 (macro) | 0.45367 | 0.94872 | +0.49505 | +109.11 |
| TomatoVillage | Accuracy | 0.64859 | 0.97397 | +0.32538 | +50.17 |
| TomatoVillage | F1 (macro) | 0.38092 | 0.96631 | +0.58539 | +153.67 |

*Comparison between Stage 3 TomatoVillage-only and Stage 3 Combined, demonstrating the effectiveness of replay/rehearsal approach in preventing catastrophic forgetting and improving overall performance. TV = TomatoVillage.*

---

## Table 7: Final Model Performance Summary (Stage 3 Combined)

| Dataset | Test Samples (n) | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|---------|------------------|----------|-------------------|----------------|------------|---------------|
| PlantVillage | 2,409 | 0.99917 | 0.99919 | 0.99923 | 0.99921 | 0.99917 |
| PlantDoc | 68 | 0.95588 | 0.94881 | 0.95104 | 0.94872 | 0.95596 |
| TomatoVillage | 461 | 0.97397 | 0.98006 | 0.95509 | 0.96631 | 0.97342 |
| **Macro Average** | 2,938 | **0.97634** | **0.97602** | **0.96845** | **0.97141** | **0.97618** |

*Final model trained on all three datasets (PlantVillage + PlantDoc + TomatoVillage) using replay-based continual learning approach. Macro average computed as unweighted mean across the three datasets.*

---

## Table 8: Dataset Characteristics

| Dataset | Total Images | Training Set | Validation Set | Test Set | Number of Classes | Imaging Conditions |
|---------|--------------|--------------|----------------|----------|-------------------|-------------------|
| PlantVillage | 15,997 | 11,193 (70%) | 2,395 (15%) | 2,409 (15%) | 10 | Controlled studio |
| PlantDoc | 743 | 675 (91%) | - | 68 (9%) | 8 | Field conditions |
| TomatoVillage | 4,525 | 3,162 (70%) | 902 (20%) | 461 (10%) | 8 | Semi-controlled |
| **Combined** | **21,265** | **14,886 (70%)** | **3,190 (15%)** | **3,189 (15%)** | **15 (unified)** | **Mixed** |

*PlantDoc uses pre-existing train/test split. Combined dataset uses stratified 70/15/15 split across all datasets.*

---

## Table 9: Training Hyperparameters by Stage

| Parameter | Stage 1 | Stage 2 PD-only | Stage 2 Combined | Stage 3 TV-only | Stage 3 Combined |
|-----------|---------|-----------------|------------------|-----------------|------------------|
| Epochs | 50 | 30 | 8 | 10 | 12 |
| Learning Rate | 3×10⁻⁴ | 1×10⁻⁴ | 1×10⁻⁴ | 5×10⁻⁵ | 5×10⁻⁵ |
| Batch Size | 32 | 32 | 32 | 32 | 32 |
| Optimizer | AdamW | AdamW | AdamW | AdamW | AdamW |
| Weight Decay | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |
| LR Scheduler | Cosine + Warmup | Cosine + Warmup | Cosine + Warmup | Cosine + Warmup | Cosine + Warmup |
| Warmup Epochs | 5 | 3 | 2 | 2 | 2 |
| Precision | BF16 | BF16 | FP32 | BF16 | BF16 |
| Label Smoothing | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| Class Weights | No | Yes | No | Yes | No |
| Gradient Clipping | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

*PD = PlantDoc, TV = TomatoVillage. All models use ConvNeXt-Tiny architecture with 27.8M parameters.*

---

## Table 10: Model Architecture Specifications

| Component | Specification |
|-----------|--------------|
| Architecture | ConvNeXt-Tiny |
| Pretrained Weights | ImageNet-1K |
| Total Parameters | 27,831,663 |
| Trainable Parameters | 27,831,663 |
| Input Resolution | 224 × 224 × 3 |
| Output Classes | 15 (unified label space) |
| Loss Function | Masked Cross-Entropy |
| Framework | PyTorch 2.0 + Intel Extension for PyTorch |
| Hardware | Intel Arc B580 GPU (12GB VRAM) |
| Precision | BFloat16 (BF16) |

---

## Notes

All metrics reported are computed on held-out test sets. Macro-averaged metrics give equal weight to each class regardless of support. Weighted metrics account for class imbalance by weighting each class by its support. Statistical significance testing was not performed due to single-run experimental design.

**Abbreviations:**
- PV: PlantVillage dataset
- PD: PlantDoc dataset
- TV: TomatoVillage dataset
- BF16: Brain Floating Point 16-bit
- FP32: Floating Point 32-bit
