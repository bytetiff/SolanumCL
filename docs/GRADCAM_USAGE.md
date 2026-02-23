# Grad-CAM Визуализация для Анализа Catastrophic Forgetting

## Описание

Grad-CAM (Gradient-weighted Class Activation Mapping) позволяет визуализировать, на какие области изображения модель обращает внимание при принятии решения.

В контексте continual learning это критически важно для анализа **catastrophic forgetting**:
- Визуализация карт внимания после каждого этапа обучения
- Сравнение того, как модель "смотрит" на старые данные после обучения на новых
- Выявление изменений в паттернах внимания

## Реализованные компоненты

### 1. `src/utils/gradcam.py`

Базовая реализация Grad-CAM:

- **`GradCAM`**: Стандартный Grad-CAM для ConvNeXt
- **`GuidedGradCAM`**: Guided Grad-CAM для более детальной визуализации

```python
from src.utils import GradCAM
from src.models import create_model

# Создаем модель
model = create_model(num_classes=15, device='xpu')

# Создаем Grad-CAM
gradcam = GradCAM(model)

# Генерируем CAM для изображения
cam = gradcam.generate_cam(image_tensor, target_class=5)
```

### 2. `src/evaluators/gradcam_visualizer.py`

Высокоуровневый визуализатор:

- **`visualize_sample()`**: Визуализация для одного изображения
- **`visualize_batch()`**: Визуализация для батча
- **`compare_stages()`**: Сравнение карт внимания между этапами обучения

```python
from src.evaluators import GradCAMVisualizer

visualizer = GradCAMVisualizer(model, device='xpu')

# Визуализация батча
visualizer.visualize_batch(
    data_loader=test_loader,
    class_names=class_names,
    save_dir="results/gradcam",
    num_samples=16
)

# Сравнение этапов
visualizer.compare_stages(
    model_checkpoints={
        'Stage 1': 'checkpoints/stage1/best.pth',
        'Stage 2': 'checkpoints/stage2/best.pth',
        'Stage 3': 'checkpoints/stage3/best.pth'
    },
    data_loader=plantvillage_test_loader,  # Старые данные!
    class_names=class_names,
    save_dir="results/gradcam_comparison"
)
```

### 3. `visualize_gradcam.py`

CLI скрипт для визуализации:

#### Визуализация одного этапа

```bash
python visualize_gradcam.py \
    --checkpoint checkpoints/stage1/stage1_plantvillage_best.pth \
    --dataset plantvillage \
    --num-samples 16 \
    --output-dir results/gradcam
```

#### Сравнение между этапами

```bash
python visualize_gradcam.py --compare \
    --stage1 checkpoints/stage1/stage1_plantvillage_best.pth \
    --stage2 checkpoints/stage2/stage2_plantdoc_best.pth \
    --stage3 checkpoints/stage3/stage3_tomatovillage_best.pth \
    --dataset plantvillage \
    --num-samples 8 \
    --output-dir results/gradcam_comparison
```

**Важно:** Для анализа catastrophic forgetting используйте **старые данные** (например, `--dataset plantvillage`) при сравнении этапов!

## Интерпретация результатов

### Формат визуализации

Каждая визуализация содержит 3 панели:

1. **Original**: Оригинальное изображение + истинная метка
2. **Grad-CAM Heatmap**: Карта активации (красный = высокое внимание, синий = низкое)
3. **Superimposed**: Heatmap наложенный на изображение + предсказание модели

### Анализ Catastrophic Forgetting

При сравнении этапов смотрим на:

#### ✅ Хорошие признаки (без forgetting):
- Карты внимания похожи между этапами
- Модель фокусируется на тех же важных областях (например, пятна на листьях)
- Предсказания остаются корректными
- Уверенность модели (confidence) стабильна

#### ⚠️ Признаки Catastrophic Forgetting:
- **Shift внимания**: модель начинает смотреть на другие области после обучения на новых данных
- **Диффузное внимание**: карта активации становится размытой, нет четких пиков
- **Неверные предсказания**: модель начинает ошибаться на старых данных
- **Низкая уверенность**: confidence падает на классах из ранних этапов

### Пример анализа

```
Stage 1 (PlantVillage):
├─ Образец: Bacterial_spot
├─ Heatmap: Четкий фокус на бактериальных пятнах
├─ Prediction: Bacterial_spot (98.5% confidence) ✓

Stage 2 (After PlantDoc):
├─ Образец: Bacterial_spot (тот же)
├─ Heatmap: Фокус смещен на края листа
├─ Prediction: Early_blight (45.2% confidence) ✗  <- FORGETTING!

Stage 3 (After TomatoVillage):
├─ Образец: Bacterial_spot (тот же)
├─ Heatmap: Диффузное внимание по всему листу
├─ Prediction: Healthy (67.3% confidence) ✗  <- СИЛЬНОЕ FORGETTING!
```

## Рекомендуемый workflow

### После каждого этапа обучения:

1. **Визуализация текущих данных**
   ```bash
   python visualize_gradcam.py \
       --checkpoint checkpoints/stage2/best.pth \
       --dataset plantdoc \
       --num-samples 16
   ```

2. **Сравнение с предыдущими этапами на СТАРЫХ данных**
   ```bash
   python visualize_gradcam.py --compare \
       --stage1 checkpoints/stage1/best.pth \
       --stage2 checkpoints/stage2/best.pth \
       --dataset plantvillage \
       --num-samples 8
   ```

3. **Анализ результатов**
   - Проверьте shift в картах внимания
   - Сравните confidence scores
   - Найдите классы, которые больше всего "забылись"

### После всех этапов:

Полное сравнение всех 3 этапов на каждом датасете:

```bash
# PlantVillage (самые старые данные)
python visualize_gradcam.py --compare \
    --stage1 checkpoints/stage1/best.pth \
    --stage2 checkpoints/stage2/best.pth \
    --stage3 checkpoints/stage3/best.pth \
    --dataset plantvillage

# PlantDoc (средние данные)
python visualize_gradcam.py --compare \
    --stage1 checkpoints/stage1/best.pth \
    --stage2 checkpoints/stage2/best.pth \
    --stage3 checkpoints/stage3/best.pth \
    --dataset plantdoc

# TomatoVillage (новые данные)
python visualize_gradcam.py --compare \
    --stage1 checkpoints/stage1/best.pth \
    --stage2 checkpoints/stage2/best.pth \
    --stage3 checkpoints/stage3/best.pth \
    --dataset tomatovillage
```

## Интеграция с основным pipeline

Можно добавить Grad-CAM визуализацию прямо в train/evaluate скрипты:

```python
from src.evaluators import Evaluator, GradCAMVisualizer

# После оценки модели
evaluator = Evaluator(model, device, class_names)
metrics = evaluator.evaluate_and_save(test_loader, save_dir, "test")

# Добавляем Grad-CAM
gradcam_visualizer = GradCAMVisualizer(model, device)
gradcam_visualizer.visualize_batch(
    data_loader=test_loader,
    class_names=class_names,
    save_dir=save_dir / "gradcam",
    num_samples=16,
    dataset_name="test"
)
```

## Технические детали

### Целевой слой для Grad-CAM

По умолчанию используется последний convolutional слой ConvNeXt:
```python
model.convnext.encoder.stages[-1]
```

Можно указать свой слой:
```python
target_layer = model.convnext.encoder.stages[2]  # Stage 2
gradcam = GradCAM(model, target_layer=target_layer)
```

### Производительность

- Grad-CAM требует backward pass → медленнее обычного inference
- Рекомендуется визуализировать 8-16 образцов, а не весь датасет
- Поддерживает XPU/CUDA/CPU

### Совместимость

Работает с:
- ✅ ConvNeXt (Hugging Face transformers)
- ✅ Intel Arc B580 (XPU)
- ✅ BF16 mixed precision
- ✅ Любыми convolutional моделями

## Troubleshooting

### Ошибка: "Could not find target layer"

Решение: указывайте `target_layer` явно
```python
gradcam = GradCAM(model, target_layer=model.convnext.encoder.stages[-1])
```

### Карты активации выглядят шумными

Причины:
- Слишком ранний слой (попробуйте последний stage)
- Модель плохо обучена
- Слишком низкая уверенность предсказания

### Out of memory

Решения:
- Уменьшите `--batch-size`
- Уменьшите `--num-samples`
- Визуализируйте по одному образцу

## Примеры вывода

### Структура результатов

```
results/gradcam/
├── gradcam_plantvillage/
│   ├── plantvillage_sample_000.png
│   ├── plantvillage_sample_001.png
│   └── ...
└── gradcam_comparison_plantvillage/
    ├── stage_comparison_sample_000.png  <- Все 3 этапа для одного образца
    ├── stage_comparison_sample_001.png
    └── ...
```

### Формат comparison изображений

```
┌─────────────────────────────────────────────────┐
│ Original      │ Heatmap       │ Prediction      │
├─────────────────────────────────────────────────┤
│               Stage 1 (PlantVillage)            │
├─────────────────────────────────────────────────┤
│               Stage 2 (PlantDoc)                │
├─────────────────────────────────────────────────┤
│               Stage 3 (TomatoVillage)           │
└─────────────────────────────────────────────────┘
```

## Литература

- [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391)
- [Continual Learning and Catastrophic Forgetting](https://arxiv.org/abs/1312.6211)
- [ConvNeXt: A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545)
