"""
Learning Rate Scheduler с Warmup.

Cosine Annealing с Linear Warmup для стабильного обучения.
"""

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler, CosineAnnealingLR, LambdaLR, SequentialLR


def create_scheduler_with_warmup(
    optimizer: Optimizer,
    num_epochs: int,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6
) -> _LRScheduler:
    """
    Создает Cosine Annealing LR Scheduler с Linear Warmup.

    Args:
        optimizer: Оптимизатор
        num_epochs: Общее количество эпох
        warmup_epochs: Количество эпох для warmup
        min_lr: Минимальный learning rate

    Returns:
        Scheduler
    """
    if warmup_epochs <= 0:
        # Без warmup, только cosine annealing
        return CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=min_lr
        )

    # Warmup scheduler (линейный рост LR)
    def warmup_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 1.0

    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)

    # Cosine annealing scheduler (после warmup)
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs - warmup_epochs,
        eta_min=min_lr
    )

    # Объединяем: warmup → cosine
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs]
    )

    return scheduler
