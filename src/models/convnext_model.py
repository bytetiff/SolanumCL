"""
ConvNeXt модель для классификации с поддержкой Intel Extension for PyTorch.

Использует Hugging Face Transformers ConvNeXt с ImageNet весами
и адаптирует для Unified Label Space.
"""

import torch
import torch.nn as nn
from transformers import ConvNextForImageClassification, ConvNextConfig
from typing import Optional


class TomatoConvNeXt(nn.Module):
    """
    ConvNeXt Tiny для классификации заболеваний томатов.

    Особенности:
    - Использует Hugging Face Transformers
    - Pretrained на ImageNet-1k
    - Адаптированный classifier head для unified label space
    - Поддержка IPEX оптимизаций
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        drop_path_rate: float = 0.1,
        freeze_backbone: bool = False
    ):
        """
        Args:
            num_classes: Количество классов (из Unified Label Encoder)
            pretrained: Использовать ли ImageNet pretrained веса
            drop_path_rate: Drop path rate для регуляризации
            freeze_backbone: Заморозить ли backbone (для fine-tuning)
        """
        super().__init__()

        self.num_classes = num_classes

        # Загружаем pretrained ConvNeXt Tiny из Hugging Face
        if pretrained:
            # facebook/convnext-tiny-224 - официальная модель от Meta
            self.model = ConvNextForImageClassification.from_pretrained(
                "facebook/convnext-tiny-224",
                num_labels=num_classes,
                ignore_mismatched_sizes=True  # Игнорируем несовпадение размера classifier
            )
            print("[OK] Загружены ImageNet pretrained веса: facebook/convnext-tiny-224")
        else:
            # Создаем конфиг без pretrained весов
            config = ConvNextConfig(
                num_labels=num_classes,
                drop_path_rate=drop_path_rate
            )
            self.model = ConvNextForImageClassification(config)
            print("[OK] Создан ConvNeXt Tiny без pretrained весов")

        # Опционально: замораживаем backbone для fine-tuning
        if freeze_backbone:
            self._freeze_backbone()
            print("[OK] Backbone заморожен (только classifier обучается)")

    def _freeze_backbone(self):
        """Замораживает backbone, оставляя только classifier trainable"""
        # Замораживаем encoder
        for param in self.model.convnext.parameters():
            param.requires_grad = False

        # Размораживаем только classifier
        for param in self.model.classifier.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Входной тензор [B, 3, H, W]

        Returns:
            Logits [B, num_classes]
        """
        outputs = self.model(x)
        return outputs.logits

    def get_num_params(self) -> dict:
        """
        Возвращает количество параметров модели.

        Returns:
            Словарь с информацией о параметрах
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params
        }

    def unfreeze_backbone(self, num_stages: Optional[int] = None):
        """
        Размораживает backbone (полностью или последние N стадий).

        Args:
            num_stages: Количество последних стадий для разморозки (1-4).
                       None = разморозить все.
        """
        if num_stages is None:
            # Размораживаем все
            for param in self.model.parameters():
                param.requires_grad = True
            print("[OK] Весь backbone разморожен")
        else:
            # ConvNeXt имеет 4 стадии (stages)
            # Размораживаем последние num_stages стадий
            total_stages = 4
            stages_to_unfreeze = list(range(total_stages - num_stages, total_stages))

            for stage_idx in stages_to_unfreeze:
                stage = self.model.convnext.encoder.stages[stage_idx]
                for param in stage.parameters():
                    param.requires_grad = True

            print(f"[OK] Разморожены последние {num_stages} стадии backbone (stages {stages_to_unfreeze})")


def create_model(
    num_classes: int,
    pretrained: bool = True,
    drop_path_rate: float = 0.1,
    device: str = "xpu"
) -> TomatoConvNeXt:
    """
    Фабрика для создания модели.

    Args:
        num_classes: Количество классов
        pretrained: Использовать pretrained веса
        drop_path_rate: Drop path rate
        device: Устройство ("xpu", "cuda", "cpu")

    Returns:
        Модель TomatoConvNeXt
    """
    model = TomatoConvNeXt(
        num_classes=num_classes,
        pretrained=pretrained,
        drop_path_rate=drop_path_rate
    )

    # Переносим на устройство
    model = model.to(device)

    # Выводим информацию
    params_info = model.get_num_params()
    print(f"\n[OK] Модель создана:")
    print(f"  - Классов: {num_classes}")
    print(f"  - Всего параметров: {params_info['total']:,}")
    print(f"  - Обучаемых: {params_info['trainable']:,}")
    print(f"  - Замороженных: {params_info['frozen']:,}")
    print(f"  - Устройство: {device}")

    return model
