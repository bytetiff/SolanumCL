# Сводная таблица результатов - Continual Learning для томатов

## 📊 MAIN RESULTS TABLE

| Стадия | Обучение | PlantVillage (2,409) | PlantDoc (68) | TomatoVillage (461) | Avg | Примечание |
|--------|----------|----------------------|---------------|---------------------|-----|------------|
| **Stage 1** | PlantVillage | 99.62% | - | - | 99.62% | Baseline |
| **Stage 2 PlantDoc** | PlantDoc only | - | 51.47% | - | 51.47% | Over-regularization |
| **Stage 2 Combined** | PV + PD | 99.75% | 83.82% | - | 91.79% | Replay успешен |
| **Stage 3 TomatoVillage** | TV only | 99.17% | **55.88%** ⚠️ | 64.86% | 73.30% | **Catastrophic forgetting!** |
| **Stage 3 Combined** 🏆 | PV + PD + TV | **99.92%** | **95.59%** 🎉 | **97.40%** 🎉 | **97.64%** | **Replay полностью успешен!** |

*PV = PlantVillage, PD = PlantDoc, TV = TomatoVillage*

---

## 🎯 KEY INSIGHTS

### Catastrophic Forgetting Demo (Stage 3 TomatoVillage-only)
```
PlantDoc: 83.82% → 55.88% (-27.94%) ⚠️ ЗАБЫТО!
```

### Replay Success (Stage 3 Combined)
```
PlantDoc: 55.88% → 95.59% (+39.71%) ✅ ВОССТАНОВЛЕНО!
TomatoVillage: 64.86% → 97.40% (+32.54%) ✅ УЛУЧШЕНО!
```

---

## 📈 Progression Chart

```
Stage 1:  PlantVillage ─────────────────► 99.62%

Stage 2:  PlantVillage + PlantDoc ──────► PV: 99.75% | PD: 83.82%

Stage 3:
  ├─ TomatoVillage only ────────────────► PV: 99.17% | PD: 55.88% ⚠️ | TV: 64.86%
  └─ All Combined 🏆 ───────────────────► PV: 99.92% | PD: 95.59% ✅ | TV: 97.40% ✅

                                          Average: 97.64% 🏆
```

---

## 🔬 Technical Specs

| Component | Details |
|-----------|---------|
| **Model** | ConvNeXt Tiny (Hugging Face) |
| **Parameters** | 27.8M |
| **GPU** | Intel Arc B580 |
| **Precision** | BF16 (no GradScaler) |
| **Classes** | 15 (Unified Label Space) |
| **Total Images** | ~21,265 (all datasets) |
| **Loss** | MaskedCrossEntropyLoss |

---

## ✅ Main Achievements

1. ✅ **Demonstrated catastrophic forgetting**: PlantDoc -27.94% when training only on TomatoVillage
2. ✅ **Solved via replay/rehearsal**: PlantDoc +39.71% recovery
3. ✅ **97.64% average accuracy** across all 3 datasets
4. ✅ **Unified label space** (15 classes) with masked loss
5. ✅ **Grad-CAM analysis** showing model attention improvements

---

**Full details**: See [RESULTS.md](RESULTS.md)
