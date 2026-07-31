
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MaskedCrossEntropyLoss(nn.Module):

    def __init__(
        self,
        class_mask: torch.Tensor,
        weight: torch.Tensor = None,
        label_smoothing: float = 0.0
    ):
        super().__init__()
        self.class_mask = class_mask
        self.weight = weight
        self.label_smoothing = label_smoothing

        self.num_active_classes = class_mask.sum().item()

        print(f"[OK] MaskedCrossEntropyLoss:")
        print(f"  - Всего классов: {len(class_mask)}")
        print(f"  - Активных классов: {self.num_active_classes}")
        print(f"  - Маскированных: {len(class_mask) - self.num_active_classes}")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        masked_logits = logits.clone()
        masked_logits[:, ~self.class_mask] = -1e10

        loss = F.cross_entropy(
            masked_logits,
            labels,
            weight=self.weight,
            label_smoothing=self.label_smoothing
        )

        return loss


class MaskedFocalLoss(nn.Module):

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
        masked_logits = logits.clone()
        masked_logits[:, ~self.class_mask] = -1e10

        ce_loss = F.cross_entropy(
            masked_logits,
            labels,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction='none',
        )

        with torch.no_grad():
            log_pt = F.log_softmax(masked_logits, dim=1)
            log_pt = log_pt.gather(1, labels.unsqueeze(1)).squeeze(1)
            pt = torch.exp(log_pt)

        # Focal factor
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        return focal_loss.mean()
