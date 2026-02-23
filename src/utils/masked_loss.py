"""
Masked Loss для Continual Learning.

Игнорирует нерелевантные классы при вычислении loss,
чтобы не вносить шум в градиенты для классов из других датасетов.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MaskedCrossEntropyLoss(nn.Module):
    """
    CrossEntropyLoss с маской для игнорирования нерелевантных классов.

    Используется в continual learning, когда модель имеет больше классов,
    чем присутствует в текущем датасете.
    """

    def __init__(
        self,
        class_mask: torch.Tensor,
        weight: torch.Tensor = None,
        label_smoothing: float = 0.0
    ):
        """
        Args:
            class_mask: Boolean тензор [num_classes], True для релевантных классов
            weight: Веса классов (опционально)
            label_smoothing: Label smoothing (0.0 = disabled)
        """
        super().__init__()
        self.class_mask = class_mask
        self.weight = weight
        self.label_smoothing = label_smoothing

        # Подсчитываем количество активных классов
        self.num_active_classes = class_mask.sum().item()

        print(f"[OK] MaskedCrossEntropyLoss:")
        print(f"  - Всего классов: {len(class_mask)}")
        print(f"  - Активных классов: {self.num_active_classes}")
        print(f"  - Маскированных: {len(class_mask) - self.num_active_classes}")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            logits: Предсказания модели [B, num_classes]
            labels: Истинные метки [B]

        Returns:
            Скалярный loss
        """
        # Применяем маску к logits
        # Устанавливаем очень низкие значения для нерелевантных классов
        masked_logits = logits.clone()
        masked_logits[:, ~self.class_mask] = -1e10

        # Вычисляем CrossEntropyLoss на masked logits
        loss = F.cross_entropy(
            masked_logits,
            labels,
            weight=self.weight,
            label_smoothing=self.label_smoothing
        )

        return loss


class MaskedFocalLoss(nn.Module):
    """
    Focal Loss с маской для Continual Learning.

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    Преимущества перед CrossEntropyLoss:
    - Подавляет лёгкие (уверенно классифицированные) примеры
    - Фокусирует обучение на сложных примерах
    - γ=0 эквивалентен стандартному CE

    Args:
        class_mask:  Boolean тензор [num_classes], True для релевантных классов
        gamma:       Focusing parameter (рекомендуется 2.0)
        weight:      Веса классов α (опционально, для дисбаланса частот)
        label_smoothing: Label smoothing (0.0 = disabled)
    """

    def __init__(
        self,
        class_mask: torch.Tensor,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.class_mask = class_mask
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing
        self.num_active_classes = class_mask.sum().item()

        print(f"[OK] MaskedFocalLoss:")
        print(f"  - Всего классов:    {len(class_mask)}")
        print(f"  - Активных классов: {self.num_active_classes}")
        print(f"  - gamma:            {gamma}")
        print(f"  - class weights:    {'да' if weight is not None else 'нет'}")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Маскируем нерелевантные классы
        masked_logits = logits.clone()
        masked_logits[:, ~self.class_mask] = -1e10

        # Per-sample CE loss (без reduction)
        ce_loss = F.cross_entropy(
            masked_logits,
            labels,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction='none',
        )

        # p_t из softmax (не из CE, чтобы корректно работать с label_smoothing)
        with torch.no_grad():
            log_pt = F.log_softmax(masked_logits, dim=1)
            log_pt = log_pt.gather(1, labels.unsqueeze(1)).squeeze(1)
            pt = torch.exp(log_pt)

        # Focal factor
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()
