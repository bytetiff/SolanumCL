# Детальная таблица метрик по всем стадиям континуального обучения

## PlantVillage Test Set (2,409 images)

| Стадия | Обучение | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|--------|----------|----------|-------------------|----------------|------------|---------------|
| Stage 1 | PlantVillage | 0.99626 | 0.99602 | 0.99674 | 0.99626 | 0.99614 |
| Stage 2 PlantDoc-only | PlantDoc | 0.95434 | 0.95269 | 0.96022 | 0.95232 | 0.95474 |
| Stage 2 Combined | PlantVillage + PlantDoc | 0.99751 | 0.99763 | 0.99760 | 0.99760 | 0.99750 |
| Stage 3 TomatoVillage-only | TomatoVillage | 0.99170 | 0.89758 | 0.90107 | 0.89911 | 0.99216 |
| Stage 3 Combined | PlantVillage + PlantDoc + TomatoVillage | 0.99917 | 0.99919 | 0.99923 | 0.99921 | 0.99917 |

---

## PlantDoc Test Set (68 images)

| Стадия | Обучение | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|--------|----------|----------|-------------------|----------------|------------|---------------|
| Stage 2 PlantDoc-only | PlantDoc | 0.51470 | 0.55250 | 0.40955 | 0.46696 | 0.58676 |
| Stage 2 Combined | PlantVillage + PlantDoc | 0.83824 | 0.86952 | 0.84201 | 0.83740 | 0.84150 |
| Stage 3 TomatoVillage-only | TomatoVillage | 0.55882 | 0.60795 | 0.44177 | 0.45367 | 0.58934 |
| Stage 3 Combined | PlantVillage + PlantDoc + TomatoVillage | 0.95588 | 0.94881 | 0.95104 | 0.94872 | 0.95596 |

---

## TomatoVillage Test Set (461 images)

| Стадия | Обучение | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|--------|----------|----------|-------------------|----------------|------------|---------------|
| Stage 3 TomatoVillage-only | TomatoVillage | 0.64859 | 0.46402 | 0.34326 | 0.38092 | 0.73651 |
| Stage 3 Combined | PlantVillage + PlantDoc + TomatoVillage | 0.97397 | 0.98006 | 0.95509 | 0.96631 | 0.97342 |

---

## Сводная таблица всех метрик

### Accuracy

| Стадия | PlantVillage | PlantDoc | TomatoVillage |
|--------|--------------|----------|---------------|
| Stage 1 | 0.99626 | - | - |
| Stage 2 PlantDoc-only | 0.95434 | 0.51470 | - |
| Stage 2 Combined | 0.99751 | 0.83824 | - |
| Stage 3 TomatoVillage-only | 0.99170 | 0.55882 | 0.64859 |
| Stage 3 Combined | 0.99917 | 0.95588 | 0.97397 |

### F1-score (macro)

| Стадия | PlantVillage | PlantDoc | TomatoVillage |
|--------|--------------|----------|---------------|
| Stage 1 | 0.99626 | - | - |
| Stage 2 PlantDoc-only | 0.95232 | 0.46696 | - |
| Stage 2 Combined | 0.99760 | 0.83740 | - |
| Stage 3 TomatoVillage-only | 0.89911 | 0.45367 | 0.38092 |
| Stage 3 Combined | 0.99921 | 0.94872 | 0.96631 |

### F1-score (weighted)

| Стадия | PlantVillage | PlantDoc | TomatoVillage |
|--------|--------------|----------|---------------|
| Stage 1 | 0.99614 | - | - |
| Stage 2 PlantDoc-only | 0.95474 | 0.58676 | - |
| Stage 2 Combined | 0.99750 | 0.84150 | - |
| Stage 3 TomatoVillage-only | 0.99216 | 0.58934 | 0.73651 |
| Stage 3 Combined | 0.99917 | 0.95596 | 0.97342 |

### Precision (macro)

| Стадия | PlantVillage | PlantDoc | TomatoVillage |
|--------|--------------|----------|---------------|
| Stage 1 | 0.99602 | - | - |
| Stage 2 PlantDoc-only | 0.95269 | 0.55250 | - |
| Stage 2 Combined | 0.99763 | 0.86952 | - |
| Stage 3 TomatoVillage-only | 0.89758 | 0.60795 | 0.46402 |
| Stage 3 Combined | 0.99919 | 0.94881 | 0.98006 |

### Recall (macro)

| Стадия | PlantVillage | PlantDoc | TomatoVillage |
|--------|--------------|----------|---------------|
| Stage 1 | 0.99674 | - | - |
| Stage 2 PlantDoc-only | 0.96022 | 0.40955 | - |
| Stage 2 Combined | 0.99760 | 0.84201 | - |
| Stage 3 TomatoVillage-only | 0.90107 | 0.44177 | 0.34326 |
| Stage 3 Combined | 0.99923 | 0.95104 | 0.95509 |

---

## Изменения метрик (Delta)

### Catastrophic Forgetting (Stage 3 TomatoVillage-only vs Stage 2 Combined)

| Датасет | Метрика | Stage 2 Combined | Stage 3 TomatoVillage-only | Delta | Статус |
|---------|---------|------------------|---------------------------|-------|--------|
| PlantVillage | Accuracy | 0.99751 | 0.99170 | -0.00581 | ✅ Сохранен |
| PlantVillage | F1 (macro) | 0.99760 | 0.89911 | -0.09849 | ⚠️ Частичное забывание |
| **PlantDoc** | **Accuracy** | **0.83824** | **0.55882** | **-0.27942** | ⚠️ **CATASTROPHIC FORGETTING** |
| **PlantDoc** | **F1 (macro)** | **0.83740** | **0.45367** | **-0.38373** | ⚠️ **CATASTROPHIC FORGETTING** |

### Replay Success (Stage 3 Combined vs Stage 3 TomatoVillage-only)

| Датасет | Метрика | Stage 3 TomatoVillage-only | Stage 3 Combined | Delta | Улучшение |
|---------|---------|---------------------------|------------------|-------|-----------|
| PlantVillage | Accuracy | 0.99170 | 0.99917 | +0.00747 | +0.75% |
| PlantVillage | F1 (macro) | 0.89911 | 0.99921 | +0.10010 | +10.01% |
| **PlantDoc** | **Accuracy** | **0.55882** | **0.95588** | **+0.39706** | **+39.71%** 🎉 |
| **PlantDoc** | **F1 (macro)** | **0.45367** | **0.94872** | **+0.49505** | **+49.51%** 🎉 |
| **TomatoVillage** | **Accuracy** | **0.64859** | **0.97397** | **+0.32538** | **+32.54%** 🎉 |
| **TomatoVillage** | **F1 (macro)** | **0.38092** | **0.96631** | **+0.58539** | **+58.54%** 🎉 |

---

## Финальные результаты (Stage 3 Combined)

| Датасет | Test Size | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | F1 (weighted) |
|---------|-----------|----------|-------------------|----------------|------------|---------------|
| PlantVillage | 2,409 | 0.99917 | 0.99919 | 0.99923 | 0.99921 | 0.99917 |
| PlantDoc | 68 | 0.95588 | 0.94881 | 0.95104 | 0.94872 | 0.95596 |
| TomatoVillage | 461 | 0.97397 | 0.98006 | 0.95509 | 0.96631 | 0.97342 |
| **Macro Average** | **2,938** | **0.97634** | **0.97602** | **0.96845** | **0.97141** | **0.97618** |
