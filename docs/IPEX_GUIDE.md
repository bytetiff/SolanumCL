# Intel Extension for PyTorch - Руководство для Intel Arc B580

## ⚠️ Критические ограничения

### GradScaler НЕ ПОДДЕРЖИВАЕТСЯ
Intel Arc B580 (и вся серия A/B) **не имеет нативной поддержки FP64**, что требуется для `torch.amp.GradScaler`.

**Вывод**: Использовать **BF16 без GradScaler** для mixed precision обучения.

---

## 🚀 Quick Start

### Минимальный пример

```python
import torch
import intel_extension_for_pytorch as ipex  # ВАЖНО: сразу после torch!

# Проверка XPU
device = torch.device("xpu") if torch.xpu.is_available() else torch.device("cpu")
print(f"Using device: {device}")

# Создание модели
model = ConvNextTiny().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Оптимизация через IPEX
model, optimizer = ipex.optimize(
    model,
    optimizer=optimizer,
    dtype=torch.bfloat16
)
```

---

## 📊 Training Loop

### Полный пример с BF16 (рекомендуется)

```python
import torch
import intel_extension_for_pytorch as ipex

# Настройка
device = torch.device("xpu")
model = model.to(device)
criterion = criterion.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

# Оптимизация модели и оптимизатора
model, optimizer = ipex.optimize(
    model,
    optimizer=optimizer,
    dtype=torch.bfloat16
)

# Training loop
model.train()
for epoch in range(num_epochs):
    for batch_idx, (data, target) in enumerate(train_loader):
        # Перенос данных на XPU
        data = data.to(device)
        target = target.to(device)

        # Обнуление градиентов
        optimizer.zero_grad()

        # Forward pass с autocast (BF16)
        with torch.xpu.amp.autocast(enabled=True, dtype=torch.bfloat16):
            output = model(data)
            loss = criterion(output, target)

        # Backward pass (БЕЗ GradScaler!)
        loss.backward()

        # Optimizer step
        optimizer.step()

        # Логирование
        if batch_idx % 10 == 0:
            print(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {loss.item():.4f}')
```

---

## 🎯 Inference с оптимизацией

```python
import torch
import intel_extension_for_pytorch as ipex

# Режим eval
model.eval()

# Оптимизация для инференса (без оптимизатора)
model = ipex.optimize(model, dtype=torch.bfloat16)

# Inference
with torch.no_grad():
    with torch.xpu.amp.autocast(enabled=True, dtype=torch.bfloat16):
        for data, target in test_loader:
            data = data.to("xpu")
            output = model(data)
            # predictions...
```

---

## 🔧 DataLoader оптимизация

### Рекомендации для производительности

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=64,  # Начать с 64, подбирать под 12GB VRAM
    shuffle=True,
    num_workers=4,  # 4-6 workers для i5-12400F
    pin_memory=True,  # Ускоряет перенос данных
    persistent_workers=True  # Переиспользование workers
)
```

---

## 📈 Поддерживаемые типы данных

| Тип | Поддержка | Рекомендация |
|-----|-----------|--------------|
| **FP32** | ✅ Да | Baseline |
| **BF16** | ✅ Да | **Рекомендуется для Arc B580** |
| **FP16** | ✅ Да | Возможно, но BF16 стабильнее |
| **FP64** | ❌ Нет | Не использовать |

**Выбор**: **BF16** - лучший баланс скорости и стабильности для Arc B580.

---

## 🛠️ Cosine Annealing LR + Warmup

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR

# Warmup scheduler
def warmup_lambda(epoch):
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    return 1.0

warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)

# Cosine scheduler
cosine_scheduler = CosineAnnealingLR(
    optimizer,
    T_max=num_epochs - warmup_epochs,
    eta_min=1e-6
)

# Объединение: Warmup → Cosine
scheduler = SequentialLR(
    optimizer,
    schedulers=[warmup_scheduler, cosine_scheduler],
    milestones=[warmup_epochs]
)

# В training loop после optimizer.step()
scheduler.step()
```

---

## 🐛 Отладка и профилирование

### Проверка использования памяти

```python
import torch

# Текущая память
print(f"Allocated: {torch.xpu.memory_allocated() / 1e9:.2f} GB")
print(f"Reserved: {torch.xpu.memory_reserved() / 1e9:.2f} GB")

# Очистка кеша
torch.xpu.empty_cache()
```

### Синхронизация для точных измерений времени

```python
import time

torch.xpu.synchronize()  # Дождаться завершения всех операций
start_time = time.time()

# ... операции на XPU ...

torch.xpu.synchronize()
elapsed = time.time() - start_time
print(f"Time: {elapsed:.4f}s")
```

---

## ⚡ Оптимизация производительности

### 1. Channels Last Memory Format (автоматически)
IPEX автоматически конвертирует модель в channels last формат при вызове `ipex.optimize()`.

### 2. Batch Size подбор
```python
# Начать с 64 и увеличивать до максимума (без OOM)
# Для 12GB VRAM и ConvNeXt Tiny:
# - FP32: ~64-128
# - BF16: ~128-256
```

### 3. torch.compile (опционально)
```python
# PyTorch 2.0+ compile для дополнительного ускорения
model = torch.compile(model)
```

---

## 📚 Best Practices Checklist

- [ ] Импортировать `intel_extension_for_pytorch` сразу после `torch`
- [ ] Использовать `torch.bfloat16` для mixed precision
- [ ] НЕ использовать `GradScaler` на Arc B580
- [ ] Использовать `ipex.optimize()` для модели и оптимизатора
- [ ] Установить `pin_memory=True` в DataLoader
- [ ] Использовать `torch.xpu.synchronize()` для точных измерений
- [ ] Проверять память с `torch.xpu.memory_allocated()`
- [ ] Подобрать оптимальный batch size под 12GB VRAM

---

## 🔗 Полезные ссылки

- [PyTorch XPU Getting Started](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
- [Intel Extension for PyTorch Docs](https://intel.github.io/intel-extension-for-pytorch/xpu/latest/)
- [Intel Arc GPU PyTorch Blog](https://pytorch.org/blog/intel-gpu-support-pytorch-2-5/)
- [GitHub: intel-extension-for-pytorch](https://github.com/intel/intel-extension-for-pytorch)

---

## 📝 Миграция с CUDA

Просто заменить `"cuda"` на `"xpu"`:

```python
# CUDA → XPU
model.to("cuda")    →  model.to("xpu")
data.to("cuda")     →  data.to("xpu")
torch.cuda.is_available()  →  torch.xpu.is_available()
torch.cuda.synchronize()   →  torch.xpu.synchronize()
```

**Важно**: Не использовать `torch.cuda.amp.GradScaler` - заменить на autocast без scaling!
