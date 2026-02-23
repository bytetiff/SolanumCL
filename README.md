# Tomato Disease Classification — Continual Learning Research

Исследование катастрофического забывания (Catastrophic Forgetting) при последовательном обучении ConvNeXt Tiny на трёх датасетах заболеваний томатов.

Сравниваются две стратегии:
- **Sequential Fine-tuning** (нижняя граница, Naive CL) — обучение по этапам без сохранения старых данных
- **Joint Training** (верхняя граница) — совместное обучение на всех доступных данных

---

## Аппаратное обеспечение

| Компонент | Характеристика |
|-----------|----------------|
| GPU | Intel Arc B580 12 GB |
| Device | `torch.xpu` (Intel Extension for PyTorch) |
| CPU | Intel Core i5-12400F |
| RAM | 32 GB DDR4 |

---

## Технологический стек

- **Framework**: PyTorch 2.x + Intel Extension for PyTorch (IPEX)
- **Model**: ConvNeXt Tiny (ImageNet pretrained, веса заморожены до финального слоя)
- **Loss**: MaskedFocalLoss (маскирует классы вне текущего датасета)
- **Config**: YAML
- **Logging**: TensorBoard + CSV
- **Visualization**: Matplotlib, GradCAM

---

## Датасеты

| Датасет | Классов томата | Изображений | Разбиение |
|---------|---------------|-------------|-----------|
| PlantVillage (PV) | 10 | ~15 000 | 70 / 15 / 15 (seed=42) |
| PlantDoc (PD) | 9 | ~677 | официальный train/test |
| Tomato-Village (TV) | 8 | ~4 526 | официальный train/val/test |
| **Итого** | **15 уникальных** | **~20 000** | |

`UnifiedLabelEncoder` объединяет все 15 классов до начала обучения — размер выходного слоя фиксирован на протяжении всех этапов.

---

## Структура этапов

```mermaid
flowchart LR
    subgraph SEQ["Sequential Fine-tuning (нижняя граница)"]
        direction TB
        S1["Stage 1\nPlantVillage\n10 классов"]
        S2["Stage 2\nPlantDoc\n9 классов"]
        S3["Stage 3\nTomato-Village\n8 классов"]
        S1 -->|"только PD"| S2 -->|"только TV"| S3
    end

    subgraph CMB["Joint Training (верхняя граница)"]
        direction TB
        C1["Stage 1\nPlantVillage\n10 классов"]
        C2["Stage 2c\nPV + PD"]
        C3["Stage 3c\nPV + PD + TV"]
        C1 -->|"PV + PD"| C2 -->|"PV + PD + TV"| C3
    end

    SEQ -. "сравнение" .- CMB
```

---

## Результаты (10 прогонов, mean ± std)

### Accuracy

| Этап / Датасет | Sequential | Combined |
|----------------|-----------|---------|
| Stage 1 → PV | 99.56% ± 0.17% | — |
| Stage 2 → PV | 95.62% ± 1.46% | 99.66% ± 0.16% |
| Stage 2 → PD | 55.91% ± 2.42% | 80.15% ± 8.49% |
| Stage 3 → PV | 93.07% ± 3.51% | 99.65% ± 0.21% |
| Stage 3 → PD | 36.52% ± 8.19% | 84.09% ± 3.52% |
| Stage 3 → TV | 60.46% ± 7.74% | 94.19% ± 0.96% |

### Метрики забывания

| Метрика | Sequential | Combined |
|---------|-----------|---------|
| BWT | -12.94% ± 5.94% | +14.13% ± 2.25% |
| Avg Forgetting Measure | +12.94% ± 5.94% | -14.13% ± 2.25% |

Все сравнения: **p < 0.001** (парный t-тест Стьюдента, n=10).

Подробная агрегированная таблица: `reports/aggregate_metrics.txt`
Полная таблица по каждому прогону: `reports/full_table.csv`

---

## Структура проекта

```
tomato-ml-v2/
├── src/                        # Библиотека проекта
│   ├── data/                   # Датасеты, LabelEncoder, сплиты
│   ├── models/                 # ConvNeXt Tiny
│   ├── trainers/               # Trainer (BF16 AMP, MaskedFocalLoss)
│   ├── evaluators/             # Evaluator, GradCAM visualizer
│   └── utils/                  # GradCAM, MaskedLoss, scheduler, config
│
├── configs/                    # YAML конфиги для 5 этапов
│   ├── stage1_plantvillage.yaml
│   ├── stage2_plantdoc.yaml
│   ├── stage2_combined.yaml
│   ├── stage3_tomatovillage.yaml
│   └── stage3_combined.yaml
│
├── scripts/
│   ├── train/                  # 5 скриптов обучения
│   │   ├── train_stage1.py
│   │   ├── train_stage2.py
│   │   ├── train_stage2_combined.py
│   │   ├── train_stage3.py
│   │   └── train_stage3_combined.py
│   ├── evaluate/               # Оценка по этапам и датасетам (9 скриптов)
│   ├── gradcam/                # GradCAM визуализации (12 скриптов)
│   ├── metrics/                # Forgetting, BWT, агрегация, графики (5 скриптов)
│   └── experiment/             # Оркестраторы многократных прогонов
│       ├── run_all_experiments.py   # Точка входа: запуск N прогонов
│       ├── run_experiment.py        # Один полный прогон
│       └── evaluate_all.py          # Все 11 оценок для одного прогона
│
├── tools/                      # Разовые утилиты (дедупликация, визуализация)
│
├── reports/                    # Все артефакты выходных данных
│   ├── runs/run_XX/            # Метрики и матрицы по каждому прогону
│   ├── plots/                  # Графики (5 PNG)
│   ├── aggregate_metrics.txt   # Сводная таблица mean ± std + t-тест
│   └── full_table.csv          # Все 10 прогонов × все метрики
│
├── checkpoints/                # Веса моделей
├── logs/                       # TensorBoard / CSV логи
├── docs/                       # Дополнительная документация
├── requirements.txt
└── setup_env.bat
```

---

## Установка

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Для Intel Arc GPU:
```bash
pip install torch torchvision intel-extension-for-pytorch
```

---

## Запуск

> Все команды выполняются из корня проекта.

### Полный эксперимент (10 прогонов)

```bash
python scripts/experiment/run_all_experiments.py
```

Флаги:
```bash
--num-runs 3        # только 3 прогона (для проверки)
--start-from 4      # продолжить с прогона 04 после сбоя
--with-gradcam      # включить GradCAM (значительно дольше)
--skip-training     # только оценка (чекпоинты уже есть)
```

### Один прогон вручную

```bash
python scripts/experiment/run_experiment.py --run-id 01 --seed 42
```

### Только метрики и графики

```bash
# Агрегировать все прогоны
PYTHONUTF8=1 python scripts/metrics/aggregate_metrics.py

# Построить графики + полную таблицу CSV
PYTHONUTF8=1 python scripts/metrics/plot_metrics.py
```

### Обучение отдельного этапа

```bash
python scripts/train/train_stage1.py --config configs/stage1_plantvillage.yaml
python scripts/train/train_stage3_combined.py --config configs/stage3_combined.yaml
```

### GradCAM

```bash
python scripts/gradcam/generate_gradcam_stage3c_on_all.py   # все 3 датасета
python scripts/gradcam/generate_gradcam_stage3c_on_tv.py    # только TV
```

---

## Архитектура модели

```mermaid
flowchart TD
    IMG["Изображение\n224 × 224 × 3"]
    BB["ConvNeXt Tiny\nImageNet pretrained\nBackbone"]
    FEAT["Feature vector\n768-dim"]
    HEAD["Classification Head\nLinear(768 → 15)"]
    OUT["15 logits\n(все классы всех датасетов)"]
    MASK["MaskedFocalLoss\nнулевой вес для классов\nвне текущего датасета"]
    ULE["UnifiedLabelEncoder\n15 классов = PV(10) + PD(9) + TV(8) − пересечения"]

    IMG --> BB --> FEAT --> HEAD --> OUT --> MASK
    ULE --> MASK
```

---

## GradCAM — принцип работы

```mermaid
flowchart LR
    FWD["Forward pass\nregister_forward_hook\n→ сохраняет активации A"]
    BWD["Backward pass\nregister_full_backward_hook\n→ сохраняет градиенты G"]
    GAP["Global Avg Pool\nградиентов G по H×W\n→ веса α"]
    WS["Взвешенная сумма\nΣ αk · Ak по каналам k"]
    RELU["ReLU + нормализация"]
    OVL["Overlay тепловой карты\nна исходное изображение"]

    FWD --> BWD --> GAP --> WS --> RELU --> OVL
```

Целевой слой: `model.convnext.encoder.stages[-1]` (последний блок ConvNeXt).

---

## Статистический анализ

```mermaid
flowchart TD
    R1["run_01\nmetrics.json"]
    R2["run_02\nmetrics.json"]
    RN["...\nrun_10\nmetrics.json"]

    AGG["aggregate_metrics.py\nmean ± std по 10 прогонам"]
    TTEST["Paired t-test\nscipy.stats.ttest_rel\nSequential vs Combined"]
    OUT2["aggregate_metrics.txt\np-value, significance ***"]

    R1 & R2 & RN --> AGG --> TTEST --> OUT2
```

Парный критерий используется потому, что каждый прогон даёт **пару** (sequential, combined) с одним seed — межпрогонная вариация исключается.

---

## Ключевые технические решения

**MaskedFocalLoss** — на каждом этапе обучения лосс считается только по классам текущего датасета; остальные 15 − k выходов маскируются нулями.

**BF16 AMP без GradScaler** — требование Intel Arc B580 XPU; GradCAM генерируется в FP32 (без `ipex.optimize()`), т.к. IPEX ломает gradient hooks через layer fusion.

**GradCAM hooks**:
```python
target_layer.register_forward_hook(...)       # сохраняет активации
target_layer.register_full_backward_hook(...) # сохраняет градиенты
# target_layer = model.convnext.encoder.stages[-1]
```

**Paired t-test** — каждый прогон производит пару (sequential, combined) с одним seed, поэтому используется парный критерий (`scipy.stats.ttest_rel`), исключающий межпрогонную вариацию.
