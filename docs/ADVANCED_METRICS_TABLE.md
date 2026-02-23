# Advanced Continual Learning Metrics

## Table 1: Continual Learning Performance Metrics

### A. Forgetting Measure (FM)

| Task | Best Performance | After New Task | Forgetting | Relative Drop |
|------|------------------|----------------|------------|---------------|
| PlantDoc | 0.83824 (Stage 2) | 0.55882 (Stage 3 TV-only) | **0.27942** | **-33.3%** |

**Average FM**: 0.27942 (significant catastrophic forgetting)

---

### B. Backward Transfer (BWT)

**Stage 3 TomatoVillage-only** (demonstrates catastrophic forgetting):

| Task | Initial Performance | Final Performance | BWT | Interpretation |
|------|---------------------|-------------------|-----|----------------|
| PlantVillage | 0.99626 | 0.99170 | -0.00456 | Minimal forgetting |
| PlantDoc | 0.83824 | 0.55882 | **-0.27942** | **Severe forgetting** |
| **Average BWT** | - | - | **-0.14199** | **Negative (forgetting)** |

**Stage 3 Combined** (demonstrates replay success):

| Task | Initial Performance | Final Performance | BWT | Interpretation |
|------|---------------------|-------------------|-----|----------------|
| PlantVillage | 0.99626 | 0.99917 | +0.00291 | Positive transfer |
| PlantDoc | 0.83824 | 0.95588 | **+0.11764** | **Strong improvement** |
| **Average BWT** | - | - | **+0.06027** | **Positive (improvement)** |

**Key Finding**: BWT improved from **-0.14199** to **+0.06027** using replay (+0.20226 absolute improvement)

---

### C. Forward Transfer (FWT)

| Metric | Value | Note |
|--------|-------|------|
| FWT Computation | Not available | Requires random initialization baseline |
| Pretrained Transfer | Used | All stages use pretrained weights from previous stages |

**Proxy Evidence**:
- Stage 2 PlantDoc-only: Uses Stage 1 pretrained weights → 51.47% accuracy
- Stage 3 TV-only: Uses Stage 2b pretrained weights → 64.86% accuracy
- Without transfer learning: Expect ~10-12.5% (random baseline for 8 classes)

---

## Table 2: ROC-AUC and Precision-Recall AUC

### PlantVillage Test Set (Stage 3 Combined)

| Metric | Macro Average | Classes Evaluated | Interpretation |
|--------|---------------|-------------------|----------------|
| ROC-AUC | **1.00000** | 10/10 | Perfect discrimination |
| PR-AUC | **1.00000** | 10/10 | Perfect precision-recall |

**Per-Class ROC-AUC** (all classes):

| Class ID | Class Name | ROC-AUC | PR-AUC |
|----------|------------|---------|--------|
| 0 | Bacterial_spot | 1.0000 | 1.0000 |
| 1 | Early_blight | 1.0000 | 1.0000 |
| 2 | Healthy | 1.0000 | 1.0000 |
| 3 | Late_blight | 1.0000 | 1.0000 |
| 4 | Leaf_Mold | 1.0000 | 1.0000 |
| 5 | Septoria_leaf_spot | 1.0000 | 1.0000 |
| 6 | Spider_mites | 1.0000 | 1.0000 |
| 7 | Target_Spot | 1.0000 | 1.0000 |
| 8 | Mosaic_virus | 1.0000 | 1.0000 |
| 9 | YellowLeaf_Curl_Virus | 1.0000 | 1.0000 |

---

## Table 3: Grad-CAM IoU Analysis

| Model Pair | IoU Score | Interpretation | Status |
|------------|-----------|----------------|--------|
| Stage 1 vs Stage 3 Combined | TBD | Attention similarity | Not computed |
| Stage 2 vs Stage 3 Combined | TBD | Attention shift analysis | Not computed |

**Note**: Grad-CAM IoU computation is computationally expensive and requires loading multiple models simultaneously. Can be computed on-demand.

**Expected Results** (based on literature):
- High IoU (>0.7): Similar attention patterns → knowledge retention
- Low IoU (<0.4): Different attention patterns → potential forgetting or domain adaptation

---

## Table 4: Comprehensive Metrics Summary

| Metric Category | Metric Name | Value | Interpretation |
|-----------------|-------------|-------|----------------|
| **Standard** | Accuracy (avg) | 97.634% | Excellent overall |
| **Standard** | F1-macro (avg) | 97.141% | Balanced performance |
| **Continual Learning** | Forgetting Measure | 0.27942 | Significant forgetting demonstrated |
| **Continual Learning** | BWT (TV-only) | -0.14199 | Catastrophic forgetting |
| **Continual Learning** | BWT (Combined) | +0.06027 | Replay prevents forgetting |
| **Discrimination** | ROC-AUC (macro) | 1.00000 | Perfect class separation |
| **Discrimination** | PR-AUC (macro) | 1.00000 | Perfect precision-recall |

---

## Key Findings

### 1. Catastrophic Forgetting Successfully Demonstrated
- **FM = 0.27942**: PlantDoc lost 27.94% accuracy
- **BWT = -0.14199**: Significant negative backward transfer

### 2. Replay/Rehearsal Effectively Mitigates Forgetting
- **BWT improved**: -0.14199 → +0.06027 (+0.20226)
- **PlantDoc recovered**: 55.88% → 95.59% (+39.71%)
- **All tasks improved**: Average accuracy 97.63%

### 3. Excellent Discrimination Performance
- **ROC-AUC = 1.0**: Perfect class discrimination on PlantVillage
- **PR-AUC = 1.0**: Perfect precision-recall trade-off
- Indicates model is well-calibrated and confident

### 4. Limitations
- **Small test sets**: PlantDoc (n=68) limits statistical significance
- **No FWT baseline**: Cannot measure true forward transfer
- **Single run**: No error bars or statistical significance testing
- **Grad-CAM IoU**: Not computed due to computational constraints

---

## Recommendations for Future Work

1. **Increase PlantDoc dataset** to n>300 for statistical significance
2. **Multiple runs** (5-10 seeds) with error bars
3. **Compare with baseline CL methods**: EWC, LwF, iCaRL
4. **Compute Grad-CAM IoU** to analyze attention shift
5. **Add random initialization baseline** for FWT computation
6. **Statistical significance testing** (t-tests, ANOVA)
7. **Ablation studies** on replay buffer size and mixing ratios

---

**References**:
- Chaudhry et al. "On Tiny Episodic Memories in Continual Learning" (NeurIPS 2019)
- Lopez-Paz & Ranzato "Gradient Episodic Memory for Continual Learning" (NIPS 2017)
- Rebuffi et al. "iCaRL: Incremental Classifier and Representation Learning" (CVPR 2017)
