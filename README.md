# Tomato Disease Classification — Class-Incremental Learning

Исследование методов **Class-Incremental Learning (Class-IL)** на датасете LeafNet:  
88 классов болезней растений, 14 последовательных задач (crop-as-task протокол),  
без доступа к идентификатору задачи во время инференса.

---

## Результаты (mean ± std, 10 прогонов)

| Метод | PV | PD | TV | Avg Acc | BWT | ms/b1 |
|-------|----|----|-----|---------|-----|-------|
| Naive FT *(нижняя граница)* | 98.18% ± 0.40% | 28.48% ± 7.03% | 22.33% ± 4.23% | 49.66% | −7.03% | 7.1 |
| EWC | 50.96% ± 8.30% | 46.52% ± 5.30% | 88.39% ± 1.34% | 61.95% | −32.15% | 7.2 |
| **SGFR v2** *(наш метод)* | 97.32% ± 1.07% | 47.12% ± 1.95% | 67.07% ± 0.63% | **70.50%** | −6.23% | **7.5** |
| InfLoRA | 99.78% ± 0.02% | 53.64% ± 1.06% | 55.74% ± 1.02% | 69.72% | −0.04% | 39.3 |
| EASE | 99.17% ± 0.10% | 63.33% ± 2.12% | 62.61% ± 0.95% | 75.04% | −0.98% | 40.4 |

> PV = PlantVillage (тест), PD = PlantDoc (тест), TV = TomatoVillage (тест).  
> SGFR: O(1) инференс (единый backbone forward pass), размер модели фиксирован.  
> Полная таблица: `reports/paper_table.txt`

---

## Аппаратное обеспечение

| Компонент | Значение |
|-----------|---------|
| GPU | Intel Arc B580 12 GB (`torch.xpu`) |
| CPU | Intel Core i5-12400F |
| RAM | 32 GB DDR4 |
| Framework | PyTorch 2.x + Intel Extension for PyTorch (IPEX) |
| Precision | BF16 без GradScaler (Arc A/B series не поддерживает FP64) |

---

## Структура проекта

```
tomato-ml-v2/
│
├── src/                              # Основная библиотека
│   ├── data/
│   │   ├── tomato_dataset.py         # Dataset для PV/PD/TV (Stage 1–3)
│   │   ├── label_encoder.py          # Статический энкодер (Stage 1–3)
│   │   └── incremental_label_encoder.py  # Инкрементальный энкодер (CIL)
│   ├── models/
│   │   ├── convnext_model.py         # TomatoConvNeXt, CosineClassifier
│   │   └── sgfr_buffer.py            # SGFRBuffer + алгоритмы отбора (SVD, k-center, random)
│   ├── trainers/
│   │   ├── sgfr_leafnet_trainer.py   # SGFR: SVD-geometric feature replay
│   │   ├── gacl_leafnet_trainer.py   # GACL: analytic ridge regression head
│   │   ├── ease_leafnet_trainer.py   # EASE: per-task adapters + NCM
│   │   ├── naiveft_leafnet_trainer.py# Naive FT: нижняя граница
│   │   ├── joint_leafnet_trainer.py  # Joint Training: верхняя граница
│   │   └── trainer.py                # Базовый тренер (Stage 1, supervised)
│   ├── evaluators/
│   │   ├── evaluator.py              # Метрики (acc, precision, recall, F1)
│   │   ├── buffer_coverage.py        # Анализ покрытия буфера SGFR
│   │   └── gradcam_visualizer.py     # GradCAM визуализации
│   └── utils/
│       ├── masked_loss.py            # MaskedCrossEntropyLoss
│       ├── config.py                 # Загрузка YAML конфигов
│       ├── energy_meter.py           # Замер энергопотребления
│       └── scheduler.py              # LR scheduler
│
├── scripts/
│   ├── train/                        # Запуск экспериментов
│   │   ├── train_sgfr_leafnet.py     # SGFR CIL (14 задач)
│   │   ├── train_gacl_leafnet.py     # GACL CIL
│   │   ├── train_ease_leafnet.py     # EASE CIL
│   │   ├── train_naiveft_leafnet.py  # Naive FT
│   │   ├── train_joint_leafnet.py    # Joint Training
│   │   └── train_stage1.py           # Stage-1 pretraining (Tomato, LeafNet)
│   ├── analysis/                     # Графики и таблицы для статьи
│   ├── evaluate/                     # Оценка чекпоинтов
│   └── metrics/                      # Агрегация результатов
│
├── mammoth_integration/              # Интеграция с Mammoth CL Framework
│   ├── run_mammoth.py                # EWC, LwF, iCaRL через Mammoth
│   ├── run_cil.py                    # Class-IL пайплайн
│   ├── ease_convnext.py              # TaskAdapterSet для ConvNeXt
│   ├── inflora_convnext.py           # InfLoRA адаптер для ConvNeXt
│   ├── compare_sota.py               # Сравнение методов
│   └── xpu_patch.py                  # Патч совместимости Intel XPU
│
├── configs/                          # YAML конфиги (Stage 1–3)
├── reports/                          # Артефакты результатов
│   ├── paper_table.txt               # Финальная таблица для статьи
│   ├── mammoth/                      # JSON результатов Mammoth-методов
│   ├── plots/                        # PNG графики
│   └── runs/                         # Подетальные результаты по прогонам (в .gitignore)
├── checkpoints/                      # Веса моделей (в .gitignore)
├── docs/                             # Дополнительная документация
│   └── PROJECT_STRUCTURE_AND_SGFR.md # Детальное описание архитектуры SGFR
├── requirements.txt
└── setup_env.bat                     # Настройка среды (Windows)
```

---

## Датасеты

### LeafNet (основной)
88 классов болезней растений, ~121 000 изображений.  
Разбиение: `src/data/raw/leafnet/` (в `.gitignore`, скачать отдельно).

```
leafnet/
├── Tomato__Bacterial_Spot/   (Stage 1 — pretraining)
├── Tomato__Early_Blight/
├── ...  (11 Tomato__ классов)
├── Potato__Healthy/          (Task 1 — Potato)
├── Potato__Early_Blight/
├── ...  (13 CIL задач)
```

### Stage 1–3 (дополнительно)
| Датасет | Классов | Изображений | Путь |
|---------|---------|-------------|------|
| PlantVillage (PV) | 10 | ~16 000 | `src/data/raw/plantvillage/` |
| PlantDoc (PD) | 9 | ~746 | `src/data/raw/plantdoc/` |
| TomatoVillage (TV) | 8 | ~4 525 | `src/data/raw/tomatovillage/` |

---

## Установка

```bash
# 1. Создать виртуальное окружение
python -m venv venv
venv\Scripts\activate         # Windows
# source venv/bin/activate    # Linux/macOS

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Для Intel Arc GPU (опционально, но рекомендуется)
pip install torch torchvision intel-extension-for-pytorch --index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
```

### Mammoth (для EWC, LwF, iCaRL, InfLoRA)
```bash
# Клонировать в корень проекта
git clone https://github.com/aimagelab/mammoth.git mammoth
```
Папка `mammoth/` исключена из `.gitignore` — клонируется локально.

---

## Запуск экспериментов

### Stage-1 Pretraining (Tomato, LeafNet)
```bash
python scripts/train/train_stage1.py --config configs/stage1_tomato_leafnet.yaml
```

### Class-Incremental Learning (14 задач, LeafNet)

```bash
# SGFR — SVD-geometric feature replay (наш метод)
python scripts/train/train_sgfr_leafnet.py --runs 10 --budget 50 --device xpu

# GACL — analytic ridge regression
python scripts/train/train_gacl_leafnet.py --runs 10 --device xpu

# EASE — per-task adapters + NCM
python scripts/train/train_ease_leafnet.py --runs 10 --device xpu

# Naive FT — нижняя граница
python scripts/train/train_naiveft_leafnet.py --runs 10 --device xpu

# Joint Training — верхняя граница
python scripts/train/train_joint_leafnet.py --runs 10 --freeze-backbone --device xpu
```

Флаги общие для всех CIL скриптов:
```
--runs N        Число независимых прогонов (default: 5)
--device xpu    Устройство: xpu | cuda | cpu
--resume        Возобновить с последнего чекпоинта
--save-dir DIR  Директория для сохранения результатов
```

### SGFR — дополнительные опции
```bash
# С адаптивным k* и взвешенным replay
python scripts/train/train_sgfr_leafnet.py --runs 5 --adaptive-kstar --weighted-replay

# Спектральная проекция весов (SGFR-SP, в разработке)
python scripts/train/train_sgfr_leafnet.py --runs 1 --spectral-proj

# Косинусный классификатор
python scripts/train/train_sgfr_leafnet.py --runs 5 --cosine
```

### Mammoth-методы (EWC, LwF, iCaRL)
```bash
python mammoth_integration/run_mammoth.py --model ewc --n_runs 5
python mammoth_integration/run_mammoth.py --model lwf --n_runs 5
python mammoth_integration/run_mammoth.py --model icarl --n_runs 5
```

### Анализ и визуализация
```bash
# Финальная таблица для статьи
python scripts/analysis/build_paper_table.py

# Графики сравнения методов
python scripts/analysis/plot_paper_figures.py

# Сравнение SGFR vs baselines
python mammoth_integration/compare_sota.py
```

---

## Архитектура SGFR

```
Stage-1 Pretraining              CIL Tasks 1–13
────────────────         ──────────────────────────────────
LeafNet Tomato           Each new crop (Potato, Pepper, ...)
11 classes               adds N new classes
    ↓
ConvNeXt-Tiny            Frozen backbone throughout CIL
(ImageNet init)               ↓
    ↓              ┌─────────────────────────┐
 Stage-1 ckpt ────▶│  Expandable Linear Head │
                   │  [C × 768], grows each  │
                   │  task (masked CE loss)   │
                   └─────────────────────────┘
                              ↑
                   ┌──────────────────┐
                   │   SGFR Buffer    │
                   │ Per-class SVD    │
                   │ feature replay   │
                   │ O(B·D) storage   │
                   └──────────────────┘
```

Полное описание архитектуры: [`docs/PROJECT_STRUCTURE_AND_SGFR.md`](docs/PROJECT_STRUCTURE_AND_SGFR.md)

---

## Метод SGFR

**SVD-Geometric Feature Replay** — метод Class-IL с заморо­женным backbone:

1. **Буфер признаков** — вместо изображений хранит 768-мерные feature vectors (backbone заморожен → признаки стабильны).
2. **SVD-отбор** — жадный алгоритм отбирает примеры, максимально покрывающие SVD-подпространство класса.
3. **Masked CE loss** — при обучении новой задачи маскирует логиты старых классов (нет конкуренции).
4. **Expandable head** — голова расширяется на N новых классов после каждой задачи.
5. **O(1) инференс** — один проход backbone + одно матричное умножение, размер модели фиксирован.

Вариант **SGFR-SP** (в разработке): после gradient training проецирует `w_c` на SVD-подпространство класса `c`.

---

## Ключевые технические детали

**Intel Arc B580 (XPU):**
- BF16 без GradScaler (FP64 не поддерживается Arc A/B series)
- `torch.xpu.amp.autocast(dtype=torch.bfloat16)`
- IPEX: `model, opt = ipex.optimize(model, optimizer=opt, dtype=torch.bfloat16)`

**Shared utilities (все CIL тренеры импортируют из `sgfr_leafnet_trainer`):**
- `LEAFNET_TASKS` — порядок задач по ботанической близости к томату
- `TRAIN_TF`, `TEST_TF`, `IMG_SIZE`, `_SPLIT` — общие трансформы и константы
- `_FlatDataset`, `_scan_leafnet_prefix`, `_stratified_split` — утилиты датасета

---

## Структура результатов

```
reports/
├── paper_table.txt           # Финальная таблица: accuracy + inference (mean ± std)
├── mammoth/
│   ├── ewc_results.json      # EWC (5 runs)
│   ├── lwf_results.json      # LwF (5 runs)
│   └── ease_results.json     # EASE via Mammoth (5 runs)
├── plots/
│   ├── comparison_sota.png
│   ├── radar_comparison.png
│   └── r_matrix_heatmaps.png
└── runs/                     # Подетальные JSON по каждому прогону (в .gitignore)
    ├── sgfr_leafnet_psize/
    ├── gacl_leafnet_r1.0/
    ├── ease_leafnet/
    └── ...
```
