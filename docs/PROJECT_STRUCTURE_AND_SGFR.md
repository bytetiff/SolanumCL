# Структура проекта и реализация SGFR

## 1. Структура проекта

```
tomato-ml-v2/
├── src/
│   ├── data/
│   │   ├── raw/leafnet/          # LeafNet датасет (88 классов, 121K изображений)
│   │   ├── incremental_label_encoder.py   # Инкрементальный энкодер классов
│   │   ├── label_encoder.py               # Статический энкодер (Stage 1/2/3)
│   │   └── tomato_dataset.py              # Dataset для томатов (PV/PD/TV)
│   ├── models/
│   │   ├── convnext_model.py      # TomatoConvNeXt, CosineClassifier, expand_classifier_head
│   │   └── sgfr_buffer.py         # SGFRBuffer и все алгоритмы отбора примеров
│   ├── trainers/
│   │   ├── sgfr_leafnet_trainer.py  # Главный CIL тренер SGFR (LeafNet 14 задач)
│   │   ├── ease_leafnet_trainer.py  # Тренер EASE (LeafNet 14 задач)
│   │   ├── sgfr_trainer.py          # Старый SGFR тренер (PV/PD/TV, 3 задачи)
│   │   └── trainer.py               # Stage 1 тренер (supervised)
│   ├── evaluators/
│   │   ├── evaluator.py             # Оценка модели
│   │   ├── buffer_coverage.py       # Анализ покрытия буфера
│   │   └── gradcam_visualizer.py    # GradCAM визуализации
│   └── utils/
│       ├── masked_loss.py           # MaskedCrossEntropyLoss, MaskedFocalLoss
│       ├── config.py                # Конфиг проекта
│       ├── energy_meter.py          # Замер энергопотребления
│       └── scheduler.py             # LR scheduler утилиты
│
├── scripts/
│   ├── train/
│   │   ├── train_sgfr_leafnet.py    # CLI для запуска SGFR CIL экспериментов
│   │   ├── train_ease_leafnet.py    # CLI для запуска EASE CIL экспериментов
│   │   └── train_stage1.py          # CLI для Stage-1 (Tomato pretraining)
│   └── analysis/
│       ├── plot_paper_figures.py    # Финальные графики для статьи
│       ├── build_paper_table.py     # Таблица результатов
│       └── compare_sgfr_vs_baselines.py
│
├── mammoth_integration/
│   ├── run_mammoth.py               # EWC, LwF, iCaRL через Mammoth
│   ├── ease_convnext.py             # TaskAdapterSet для EASE
│   ├── inflora_convnext.py          # InfLoRA адаптер
│   └── run_cil.py                   # Запуск CIL через Mammoth
│
├── configs/
│   ├── stage1_tomato_leafnet.yaml   # Конфиг Stage-1 на LeafNet
│   └── stage1_leafnet.yaml          # Общий конфиг LeafNet
│
├── checkpoints/
│   └── stage1_tomato_leafnet/       # Stage-1 checkpoint (Tomato-only)
│
└── reports/
    └── runs/
        ├── sgfr_leafnet_psize/           # SGFR baseline (10 runs, 57.1%)
        ├── sgfr_leafnet_psize_adaptK_projG_wReplay/  # SGFR-A (5 runs, 59.8%)
        ├── sgfr_leafnet_psize_cosine/    # SGFR + cosine head (в процессе)
        └── ease_leafnet_b64/             # EASE (1 run, 83.5%)
```

---

## 2. Датасет: LeafNet CIL (14 задач)

Задачи упорядочены по ботанической близости к томату (Solanaceae → однодольные):

| # | Культура | Классов | Изображений | Семейство |
|---|---|---|---|---|
| 0 | Tomato (Stage-1) | 11 | 17 255 | Solanaceae |
| 1 | Potato | 3 | 1 660 | Solanaceae |
| 2 | Pepper | 3 | 1 820 | Solanaceae |
| 3 | Apple | 4 | 2 358 | Rosaceae |
| 4 | Grape | 7 | 5 035 | Vitaceae |
| 5 | Cassava | 5 | 5 253 | Euphorbiaceae |
| 6 | Mango | 8 | 2 800 | Anacardiaceae |
| 7 | Cashew | 4 | 4 042 | Anacardiaceae |
| 8 | Coffee | 5 | 40 982 | Rubiaceae |
| 9 | Tea | 4 | 1 763 | Theaceae |
| 10 | OtherBig (Orange + Soybean) | 2 | 7 460 | смешанные |
| 11 | Other (7 культур) | 15 | 7 181 | смешанные |
| 12 | Maize | 6 | 19 009 | Poaceae |
| 13 | Sugarcane | 11 | 4 719 | Poaceae |
| **Итого** | | **88** | **121 337** | |

Сплит: 80% train / 10% val / 10% test, стратифицированный по классу.

---

## 3. Модель: TomatoConvNeXt

**Файл:** `src/models/convnext_model.py`

ConvNeXt-Tiny (Hugging Face `facebook/convnext-tiny-224`):
- Backbone: 27.8M параметров, выходной признак 768D (`pooler_output`)
- Голова: Linear(768, C) или CosineClassifier(768, C)
- Всего: ~28M параметров, из которых обучаемы только голова + возможно adapter

### CosineClassifier

```
ŷ = scale · (W/||W||) · (z/||z||)ᵀ
```

Убирает recency bias: предсказание зависит от угла, не от нормы весов.
Scale = 20.0 по умолчанию.

### expand_classifier_head

При появлении новых классов добавляет нейроны к голове:
- Старые веса сохраняются точно
- Новые нейроны инициализируются xavier_uniform (gain=0.01 для Linear, обычный для Cosine)

---

## 4. Метод SGFR: Spectral-Geometric Feature Replay

### 4.1 Ключевая идея

Backbone заморожен после Stage-1 → признаки стабильны между задачами.
Вместо хранения изображений храним признаковые векторы [768D].
Буфер P экземпляров на класс. Replay при обучении head на новых задачах.

**Инференс O(1):** один проход backbone → один matmul [1,768]×[88,768]ᵀ.
Не зависит от числа задач T (в отличие от EASE, где O(T) проходов).

### 4.2 Критерии отбора примеров в буфер

**Файл:** `src/models/sgfr_buffer.py`

#### S_SVD: соответствие подпространству класса

```
V_k = top-k правых сингулярных векторов матрицы признаков [N×768]
S_svd(x) = ||proj_{V_k}(x/||x||)||² ∈ [0, 1]
```

Высокое S_svd → признак лежит в "типичном" подпространстве класса.
Строится через `torch.linalg.svd`.

#### S_geom: геометрическое разнообразие

```
S_geom(x) = min_{b ∈ buffer} dist(x, b)
```

Высокое S_geom → кандидат далёк от уже отобранных примеров (покрывает буфер равномерно).

#### Utility: аддитивная комбинация

```
U(x) = α·S_svd(x) + (1-α)·S_geom_norm(x)
```

По умолчанию α=0.5. При α=1.0 → только SVD. При α=0.0 → только k-center.

### 4.3 Жадный алгоритм отбора

```python
selected = []
buffer_feats = None
for _ in range(budget):
    U = compute_utility(all_candidates, buffer_feats, V_k)
    best = argmax(U)
    selected.append(best)
    buffer_feats = cat(buffer_feats, features[best])
    remove best from candidates
```

Каждую итерацию буфер пополняется отобранным примером → следующий кандидат
максимизирует разнообразие относительно уже выбранных.

### 4.4 P-Size бюджет (log-proportional)

Вместо фиксированного бюджета на класс — пропорционального логарифму размера:

```
budget_i ∝ log(N_i + 1)
```

Суммарный бюджет B_total = budget_per_class × n_classes сохраняется.
Обеспечивает large-remainder распределение (без потерь на floor).
Гарантирует минимум k_star+1 примеров на класс.

---

## 5. Алгоритм SGFR-A (улучшения)

### A. Adaptive k* через spectral gap

Вместо фиксированного k*=5, каждый класс получает индивидуальный ранг:

```python
k* = min{k : σ_{k+1}/σ_k < 0.1}
# Fallback: min{k : Σᵢ₌₁ᵏ σᵢ² / Σσᵢ² ≥ 0.95}
```

Использует `torch.linalg.svdvals()` — дешевле полного SVD (только сингулярные числа).

### B. Projected S_geom в whitened-пространстве

При proj_geom=True расстояние вычисляется в k-мерном подпространстве V_k:

```
z_c = z_candidates @ V_k   # [B, k*]
z_b = z_buffer     @ V_k   # [M, k*]
S_geom = min_b dist(z_c, z_b)
```

Это делает геометрический критерий изотропным по главным направлениям,
согласуя его с S_SVD (оба работают в одном пространстве).

### C. Importance-weighted replay

При выборке из буфера используем utility-score как вероятность:

```python
probs = utility_scores / sum(utility_scores)
idx = torch.multinomial(probs, batch_size)
```

Примеры с высокой utility (хорошо представляющие класс) чаще попадают в replay.

---

## 6. Тренировочный цикл SGFR

**Файл:** `src/trainers/sgfr_leafnet_trainer.py`

### Инициализация

```
Stage-1 checkpoint (Tomato, 11 cls)
    ↓
Backbone заморожен (requires_grad=False)
    ↓
IPEX optimize (bfloat16, XPU)
    ↓
Tomato признаки → буфер
```

### CIL цикл (Task 1–13)

```
Для каждой задачи t:
1. Сканируем изображения → стратифицированный split 80/10/10
2. le.fit_new(classes) → получаем новые class IDs
3. expand_classifier_head(model, n_new) → голова расширена
4. extract_features() → [N, 768] через hook на classifier
5. buffer.build_and_store() → отбор P лучших примеров на класс
6. _train_task_with_replay() → обучение головы
7. evaluate_cil() по всем предыдущим задачам → R[i][t]
8. _save_sgfr_state() → checkpoint для resume
```

### Функция потерь

```python
loss = loss_new + λ · loss_replay

# loss_new: masked CE (только классы текущей задачи)
masked_logits = logits.masked_fill(~task_mask, -inf)
loss_new = CrossEntropy(masked_logits, labels)

# loss_replay: обычный CE по всем виденным классам
loss_replay = CrossEntropy(classifier(replay_feats), replay_labels)
```

Параметры: lr=3e-4, AdamW (weight_decay=0.01), CosineAnnealingLR,
10 эпох, batch_size=64, replay_ratio=0.3, λ_replay=2.0.

---

## 7. Метрики

Все метрики реализованы непосредственно в `run_sgfr_leafnet()`.

| Метрика | Формула | Источник |
|---|---|---|
| Avg Accuracy | mean(R[i][T-1] для i=0..T-1) | Lopez-Paz & Ranzato (NeurIPS 2017) |
| BWT | mean(R[i][T-1] - R[i][i]) для i=1..T-2 | Lopez-Paz & Ranzato (NeurIPS 2017) |
| Forgetting | mean(max_t R[i][t] - R[i][T-1]) для i=0..T-2 | Chaudhry et al. (ECCV 2018) |
| Plasticity | R[t][t] — точность сразу после задачи t | — |
| Inference latency | perf_counter, batch=1 и batch=32 | — |
| Buffer size | total_size × 768 × 4 байт | — |

R-matrix: R[i][j] = точность на задаче i после обучения на задаче j.

**Положительный BWT (+12.5%)** у SGFR означает, что replay консолидирует
прошлые задачи — их точность растёт по мере обучения новым задачам.

---

## 8. Текущие результаты

| Метод | Runs | Avg Acc | BWT | Inference | Позиционирование |
|---|---|---|---|---|---|
| Naive FT | 10 | 49.7% | −7.0% | O(1) | нижний baseline |
| EWC | 10 | 62.0% | −32.2% | O(1) | регуляризация |
| LwF | 1 | 52.4% | −32.4% | O(1) | distillation |
| iCaRL | 5 | 69.8% | −1.0% | O(1) | replay + proto |
| **SGFR** | 10 | **57.1%** | **+12.5%** | **O(1)** | авторский |
| **SGFR-A** | 5 | **59.8%** | **+11.6%** | **O(1)** | авторский + улучшения |
| EASE | 1 | 83.5% | −4.7% | O(T) | SOTA |

Главное позиционирование SGFR: **Pareto-трейдофф** между точностью и эффективностью.
EASE на 24% точнее, но инференс O(T) — растёт линейно с числом задач.
SGFR: O(1) инференс, один проход backbone, фиксированный размер модели.

---

## 9. Известные ограничения

1. **Tomato-bias backbone**: Stage-1 обучен только на томатах → плохие признаки
   для Potato (22%), Grape (33%), Pepper (46%). Решение: `--imagenet-only`.

2. **Малые датасеты**: Potato (1660 imgs), Tea (1763), Pepper (1820) — мало данных
   для 10 эпох. Cosine Annealing успевает сжать LR слишком быстро.

3. **Replay вытеснение**: при 88 классах и budget=50 — всего ~4400 векторов.
   Каждый класс конкурирует за место в replay batch (batch=64 × 0.3 = 19 replay).

---

## 10. Варианты запуска

```bash
# SGFR baseline
python scripts/train/train_sgfr_leafnet.py --runs 5 --budget 50

# SGFR с cosine head
python scripts/train/train_sgfr_leafnet.py --runs 5 --budget 50 --cosine

# SGFR-A (все улучшения)
python scripts/train/train_sgfr_leafnet.py --runs 5 --budget 50 \
    --adaptive-kstar --proj-geom --weighted-replay

# SGFR с ImageNet backbone (без Tomato bias)
python scripts/train/train_sgfr_leafnet.py --runs 5 --budget 50 --imagenet-only

# EASE
python scripts/train/train_ease_leafnet.py --runs 5

# Возобновление прерванного эксперимента
python scripts/train/train_sgfr_leafnet.py --runs 5 --budget 50 --resume
```
