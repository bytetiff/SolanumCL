# Результаты проекта Continual Learning для классификации болезней томатов

## 📋 Обзор проекта

Исследование **catastrophic forgetting** в континуальном обучении с использованием трёх датасетов:
- **PlantVillage**: студийные условия (15,997 images, 10 классов)
- **PlantDoc**: реальные полевые условия (743 images, 8 классов томатов)
- **TomatoVillage**: дефициты питательных веществ (4,525 images, 8 классов)

**Unified Label Space**: 15 уникальных классов болезней и дефицитов томатов

---

## 🎯 СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ

### Результаты по стадиям на отдельных test sets:

| Стадия | Датасет обучения | PlantVillage Test (2,409) | PlantDoc Test (68) | TomatoVillage Test (461) | Средняя | Примечание |
|--------|------------------|---------------------------|--------------------|--------------------------|---------|-----------|
| **Stage 1** | PlantVillage | **99.62%** | - | - | 99.62% | Baseline |
| **Stage 2 PlantDoc-only** | PlantDoc | - | **51.47%** | - | 51.47% | Маленький датасет, over-regularization |
| **Stage 2 Combined** | PlantVillage + PlantDoc | **99.75%** | **83.82%** | - | 91.79% | Replay спас PlantVillage |
| **Stage 3 TomatoVillage-only** | TomatoVillage | **99.17%** | **55.88%** ⚠️ | **64.86%** | **73.30%** | **Catastrophic forgetting на PlantDoc!** |
| **Stage 3 Combined** 🏆 | PlantVillage + PlantDoc + TomatoVillage | **99.92%** | **95.59%** 🎉 | **97.40%** 🎉 | **97.64%** 🏆 | **Replay полностью успешен!** |

---

## 📊 ДЕТАЛЬНЫЕ МЕТРИКИ ПО СТАДИЯМ

### Stage 1: PlantVillage (Baseline)
**Обучение**: 50 эпох на PlantVillage (11,193 train / 2,395 val / 2,409 test)

| Датасет | Accuracy | F1-macro | F1-weighted |
|---------|----------|----------|-------------|
| PlantVillage Test | **99.62%** | 99.62% | 99.61% |

**Вывод**: ✅ Отличная baseline модель на студийных данных

---

### Stage 2: Fine-tuning на PlantDoc

#### Stage 2 PlantDoc-only (ПРОВАЛ)
**Обучение**: 30 эпох на PlantDoc only (675 images)

| Датасет | Accuracy | F1-macro | F1-weighted |
|---------|----------|----------|-------------|
| PlantDoc Test | **51.47%** | - | - |

**Проблемы**: Over-regularization (label smoothing, class weights, 30 epochs, BF16)

---

#### Stage 2 Combined (УСПЕХ)
**Обучение**: 8 эпох на PlantVillage + PlantDoc (16,740 images, 70/15/15 split)
**Оптимизации**: FP32, lr=1e-4, no label smoothing, no class weights

| Датасет | Accuracy | F1-macro | F1-weighted |
|---------|----------|----------|-------------|
| PlantVillage Test | **99.75%** | 99.76% | 99.75% |
| PlantDoc Test | **83.82%** | 83.74% | 84.15% |

**Вывод**: ✅ Replay предотвратил catastrophic forgetting PlantVillage

---

### Stage 3: Fine-tuning на TomatoVillage

#### Stage 3 TomatoVillage-only (CATASTROPHIC FORGETTING!)
**Обучение**: 10 эпох на TomatoVillage only (3,162 train / 902 val / 461 test)

| Датасет | Accuracy | F1-macro | F1-weighted | Изменение от Stage 2 Combined |
|---------|----------|----------|-------------|-------------------------------|
| PlantVillage Test | **99.17%** | 89.91% | 99.22% | -0.58% (сохранен) |
| PlantDoc Test | **55.88%** ⚠️ | 45.37% | 58.93% | **-27.94%** ⚠️ **CATASTROPHIC FORGETTING!** |
| TomatoVillage Test | **64.86%** | 38.09% | 73.65% | baseline |

**Ключевые наблюдения**:
- ✅ **PlantVillage сохранен** благодаря overlap классов (Early_blight, Healthy, Late_blight)
- ⚠️ **PlantDoc забыт** - упал с 83.82% до 55.88% (-27.94%)
- ⚠️ Низкий recall на новых классах: Spotted Wilt Virus (28.30%), Leaf Miner (53.85%)

**Вывод**: Демонстрация catastrophic forgetting при обучении только на новых данных

---

#### Stage 3 Combined (ФИНАЛЬНАЯ МОДЕЛЬ) 🏆
**Обучение**: 12 эпох на PlantVillage + PlantDoc + TomatoVillage (~21,265 images, 70/15/15 split)
**Гиперпараметры**: BF16, lr=5e-5, no over-regularization

| Датасет | Accuracy | F1-macro | F1-weighted | Улучшение от Stage 3 only |
|---------|----------|----------|-------------|---------------------------|
| PlantVillage Test | **99.92%** 🏆 | 99.92% | 99.92% | +0.75% |
| PlantDoc Test | **95.59%** 🎉 | 94.87% | 95.60% | **+39.71%** 🎉 |
| TomatoVillage Test | **97.40%** 🎉 | 96.63% | 97.34% | **+32.54%** 🎉 |
| **Средняя** | **97.64%** 🏆 | **97.14%** | **97.62%** | **+24.34%** |

**Детальные результаты по классам (PlantDoc Test)**:
- Bacterial_spot: 100% precision, 100% recall ✅
- Early_blight: 100% precision, 100% recall ✅
- Late_blight: 100% precision, 100% recall ✅
- Leaf_Mold: 83.33% precision, 83.33% recall
- Septoria: 100% precision, 100% recall ✅
- YellowLeaf_Curl_Virus: 85.71% precision, 100% recall
- mosaic_virus: 90.00% precision, 90.00% recall
- Healthy: 100% precision, 87.50% recall

**Детальные результаты по классам (TomatoVillage Test)**:
- Early_blight: 98.04% precision, 100% recall ✅
- Late_blight: 93.81% precision, 98.91% recall
- Leaf_Miner: 98.11% precision, 100% recall ✅
- Magnesium_Deficiency: 98.96% precision, 100% recall ✅
- Nitrogen_Deficiency: 97.30% precision, 97.30% recall
- Potassium_Deficiency: 100% precision, 87.50% recall
- Spotted_Wilt_Virus: 97.83% precision, 84.91% recall
- Healthy: 100% precision, 95.45% recall ✅

**Вывод**:
✅ **REPLAY/REHEARSAL ПОЛНОСТЬЮ УСПЕШЕН!**
- PlantDoc восстановлен: 55.88% → 95.59% (+39.71%)
- TomatoVillage улучшен: 64.86% → 97.40% (+32.54%)
- PlantVillage сохранен: 99.92% (практически идеально)

---

## 🔬 КЛЮЧЕВЫЕ ВЫВОДЫ

### 1. Catastrophic Forgetting - Реальная проблема
**Stage 3 TomatoVillage-only** продемонстрировал:
- ⚠️ PlantDoc: 83.82% → **55.88%** (-27.94%) - значительное забывание
- ✅ PlantVillage: 99.75% → **99.17%** (-0.58%) - сохранен благодаря overlap классов

**Причины различия**:
- PlantVillage имеет overlap с TomatoVillage (3 общих класса)
- PlantVillage больше (15,997 vs 743) - более сильные веса
- PlantDoc более сложен (реальные полевые условия)

---

### 2. Replay/Rehearsal - Эффективное решение
**Stage 3 Combined** показал:
- ✅ PlantDoc восстановлен полностью: **95.59%** (+39.71% от stage3 only)
- ✅ TomatoVillage улучшен: **97.40%** (+32.54% благодаря большему датасету)
- ✅ PlantVillage сохранен: **99.92%** (практически идеально)

**Средняя accuracy**: 97.64% - отличный результат на всех датасетах

---

### 3. Оптимизация гиперпараметров важна
**Успех Stage 2 Combined vs провал Stage 2 PlantDoc-only**:
- ✅ Короткие эпохи (8 vs 30)
- ✅ FP32 вместо BF16 для маленьких датасетов
- ✅ Без over-regularization (no label smoothing, no class weights)

---

### 4. Unified Label Space работает
**Masked Cross Entropy Loss** позволил:
- ✅ Единая модель для всех 15 классов
- ✅ Частичная активация классов per-датасет
- ✅ Континуальное обучение без изменения архитектуры

---

## 🎯 ТЕХНИЧЕСКИЕ ДЕТАЛИ

### Архитектура
- **Модель**: ConvNeXt Tiny (Hugging Face transformers)
- **Pretrained**: ImageNet weights
- **Параметров**: 27,831,663
- **Input size**: 224x224
- **Output classes**: 15 (unified label space)

### Оборудование
- **GPU**: Intel Arc B580
- **Framework**: PyTorch + Intel Extension for PyTorch (IPEX)
- **Precision**: BF16 (natively supported on Arc B580)
- **No GradScaler**: Arc B580 не поддерживает FP64

### Датасеты
1. **PlantVillage**: 15,997 images, 10 классов
   - Split: 70/15/15 (11,193 / 2,395 / 2,409)
   - Условия: студийные фото, чистый фон

2. **PlantDoc**: 743 images, 8 классов томатов
   - Split: pre-split train/test (675 / 68)
   - Условия: реальные полевые фото, сложный фон

3. **TomatoVillage**: 4,525 images, 8 классов
   - Split: pre-split train/val/test (3,162 / 902 / 461)
   - Особенность: дефициты питательных веществ (Mg, N, K)

### Аугментации (train)
- RandomResizedCrop (224x224)
- RandomHorizontalFlip (p=0.5)
- RandomVerticalFlip (p=0.3)
- RandomRotation (±15°)
- ColorJitter (brightness, contrast, saturation, hue)
- ImageNet normalization

---

## 📈 GRAD-CAM АНАЛИЗ

### Stage 2: PlantDoc-only vs Stage 2 Combined
**Ключевые наблюдения**:
- **Stage 2 PlantDoc-only**: Фокус разбросан, смотрит на фон
- **Stage 2 Combined**: Четкий фокус на центральной части листа
- **Вывод**: Объединение датасетов помогло модели научиться игнорировать фон

### Проблема PlantVillage Stage 1
- Модель фокусируется на **студийном фоне**, а не на листьях
- Stage 2 Combined **исправил** это, научившись смотреть на сами листья

---

## 🏆 ИТОГОВЫЕ ДОСТИЖЕНИЯ

### ✅ Реализовано
1. **3-стадийный continual learning pipeline**
   - Stage 1: PlantVillage (baseline)
   - Stage 2: + PlantDoc (реальные условия)
   - Stage 3: + TomatoVillage (новые классы)

2. **Продемонстрирована проблема catastrophic forgetting**
   - Stage 3 TomatoVillage-only: PlantDoc упал на 27.94%

3. **Решена через replay/rehearsal**
   - Stage 3 Combined: восстановление PlantDoc на +39.71%
   - Средняя accuracy **97.64%** на всех датасетах

4. **Unified Label Space + Masked Loss**
   - Единая модель для 15 классов
   - Континуальное обучение без изменения архитектуры

5. **Grad-CAM визуализация**
   - Анализ attention maps
   - Выявление проблем с фокусом на фоне

### 📊 Финальные метрики
- **PlantVillage**: 99.92% (практически идеально)
- **PlantDoc**: 95.59% (отличная generalization)
- **TomatoVillage**: 97.40% (новые классы изучены)
- **Средняя**: 97.64% 🏆

---

## 💡 ПРАКТИЧЕСКИЕ РЕКОМЕНДАЦИИ

### Для предотвращения catastrophic forgetting:
1. ✅ **Используйте replay/rehearsal**: включайте старые данные при обучении на новых
2. ✅ **Короткие эпохи**: 8-12 эпох для fine-tuning
3. ✅ **Низкий learning rate**: 1e-4 → 5e-5 для последовательных стадий
4. ✅ **Избегайте over-regularization** на маленьких датасетах
5. ✅ **Используйте overlap классов**: помогает сохранить старые знания

### Для работы с маленькими датасетами:
1. ✅ **FP32 более стабилен**, чем BF16/FP16
2. ✅ **Не используйте label smoothing** (<1000 samples)
3. ✅ **Class weights осторожно**: могут помешать, если дисбаланс естественный
4. ✅ **Короткие эпохи** (8-10 vs 30-50)

### Для Intel Arc B580:
1. ✅ **BF16 нативно поддерживается**
2. ⚠️ **GradScaler НЕ работает** (требует FP64)
3. ✅ **IPEX оптимизация** улучшает производительность
4. ✅ **Используйте torch.xpu.amp.autocast** без scaling

---

## 📁 Структура проекта

```
tomato-ml-v2/
├── configs/                    # Конфигурации для всех стадий
│   ├── stage1_plantvillage.yaml
│   ├── stage2_plantdoc.yaml
│   ├── stage2_combined.yaml
│   ├── stage3_tomatovillage.yaml
│   └── stage3_combined.yaml
├── src/
│   ├── data/                   # Датасеты и трансформации
│   │   ├── label_encoder.py    # Unified Label Encoder
│   │   ├── tomato_dataset.py   # Custom Dataset
│   │   └── transforms.py
│   ├── models/                 # Модели
│   │   └── convnext_model.py   # ConvNeXt from Hugging Face
│   ├── trainers/               # Training loop
│   │   └── trainer.py
│   ├── evaluators/             # Evaluation + Grad-CAM
│   │   ├── evaluator.py
│   │   ├── gradcam_visualizer.py
│   │   └── __init__.py
│   └── utils/                  # Utilities
│       ├── masked_loss.py      # MaskedCrossEntropyLoss
│       └── scheduler.py
├── train_stage1.py             # Stage 1 training
├── train_stage2.py             # Stage 2 PlantDoc-only
├── train_stage2_combined.py    # Stage 2 Combined
├── train_stage3.py             # Stage 3 TomatoVillage-only
├── train_stage3_combined.py    # Stage 3 Combined
├── evaluate_separate.py        # Evaluate stage2_combined
├── evaluate_stage3_separate.py # Evaluate stage3 only
├── evaluate_stage3_combined_separate.py  # Evaluate stage3_combined
├── visualize_gradcam.py        # Grad-CAM visualization
├── checkpoints/                # Model checkpoints
├── logs/                       # Training logs
└── reports/                    # Confusion matrices, reports
    └── confusion_matrices/
```

---

## 🎓 НАУЧНАЯ ЗНАЧИМОСТЬ

Этот проект демонстрирует:

1. **Catastrophic Forgetting** - реальная проблема в continual learning
   - Quantified: PlantDoc accuracy drop от 83.82% до 55.88% (-27.94%)

2. **Replay/Rehearsal** - эффективное решение
   - Quantified: восстановление до 95.59% (+39.71%)

3. **Dataset Size & Overlap** влияют на forgetting
   - PlantVillage сохранен благодаря overlap классов
   - PlantDoc забыт из-за маленького размера

4. **Unified Label Space** позволяет континуальное обучение
   - Без изменения архитектуры
   - Masked loss для частичной активации классов

---

## 📚 REFERENCES

- **ConvNeXt**: Liu et al., "A ConvNet for the 2020s", CVPR 2022
- **Replay/Rehearsal**: Robins, "Catastrophic Forgetting, Rehearsal and Pseudorehearsal", Connection Science 1995
- **Intel Extension for PyTorch**: https://github.com/intel/intel-extension-for-pytorch
- **PlantVillage Dataset**: Hughes & Salathé, "An open access repository of images on plant health", 2015
- **Grad-CAM**: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks", ICCV 2017

---

## 🔗 CITATION

```bibtex
@misc{tomato_continual_learning_2026,
  title={Continual Learning for Tomato Disease Classification: A Replay-Based Approach},
  author={Your Name},
  year={2026},
  note={Research project on catastrophic forgetting prevention}
}
```

---

**Дата**: 2026-02-18
**Модель**: ConvNeXt Tiny (Hugging Face)
**GPU**: Intel Arc B580
**Framework**: PyTorch + IPEX
**Финальная Accuracy**: 97.64% (average across all datasets)
