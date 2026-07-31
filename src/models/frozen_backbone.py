"""Frozen image backbones with an expanding linear classifier head."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    feature_dim: int
    pretraining: str


class FrozenFeatureClassifier(nn.Module):
    """Small wrapper exposing ``model.classifier`` and ``extract_features``.

    SGFR trains only the classifier head over cached features.  This wrapper
    keeps that contract independent of the concrete torchvision backbone.
    """

    def __init__(
        self,
        *,
        feature_extractor: nn.Module,
        feature_dim: int,
        num_classes: int,
        backbone_name: str,
        pretraining: str,
        feature_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        self.model = _FrozenFeatureCore(
            feature_extractor=feature_extractor,
            feature_dim=feature_dim,
            num_classes=num_classes,
            feature_fn=feature_fn,
        )
        self.num_classes = num_classes
        self.backbone_name = backbone_name
        self.feature_dim = feature_dim
        self.pretraining = pretraining
        self._freeze_backbone()

    def _freeze_backbone(self) -> None:
        for param in self.model.feature_extractor.parameters():
            param.requires_grad = False
        for param in self.model.classifier.parameters():
            param.requires_grad = True

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.extract_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def get_num_params(self) -> dict[str, int]:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total_params,
            "trainable": trainable_params,
            "frozen": total_params - trainable_params,
        }


class _FrozenFeatureCore(nn.Module):
    def __init__(
        self,
        *,
        feature_extractor: nn.Module,
        feature_dim: int,
        num_classes: int,
        feature_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor] | None,
    ) -> None:
        super().__init__()
        self.feature_extractor = feature_extractor
        self.classifier = nn.Linear(feature_dim, num_classes)
        self._feature_fn = feature_fn

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if self._feature_fn is not None:
            features = self._feature_fn(self.feature_extractor, x)
        else:
            features = self.feature_extractor(x)
        return features.flatten(1).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


def build_torchvision_backbone(
    backbone: str,
    *,
    num_classes: int,
    pretrained: bool = True,
) -> FrozenFeatureClassifier:
    """Build a frozen torchvision backbone with a trainable linear head."""
    name = backbone.lower()
    if name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        base = resnet18(weights=weights)
        feature_dim = int(base.fc.in_features)
        pretraining = "imagenet1k" if weights is not None else "none"
    elif name == "resnet34":
        from torchvision.models import ResNet34_Weights, resnet34

        weights = ResNet34_Weights.DEFAULT if pretrained else None
        base = resnet34(weights=weights)
        feature_dim = int(base.fc.in_features)
        pretraining = "imagenet1k" if weights is not None else "none"
    elif name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        base = resnet50(weights=weights)
        feature_dim = int(base.fc.in_features)
        pretraining = "imagenet1k" if weights is not None else "none"
    elif name == "swin_t":
        from torchvision.models import Swin_T_Weights, swin_t

        weights = Swin_T_Weights.DEFAULT if pretrained else None
        base = swin_t(weights=weights)
        feature_dim = int(base.head.in_features)
        pretraining = "imagenet1k" if weights is not None else "none"
    else:
        raise ValueError(
            "unsupported torchvision backbone: "
            f"{backbone!r}; expected one of: resnet18, resnet34, resnet50, swin_t"
        )

    if name.startswith("resnet"):
        feature_extractor = nn.Sequential(*list(base.children())[:-1])
        feature_fn = None
    else:
        feature_extractor = base
        feature_fn = _swin_features

    return FrozenFeatureClassifier(
        feature_extractor=feature_extractor,
        feature_dim=feature_dim,
        num_classes=num_classes,
        backbone_name=name,
        pretraining=pretraining,
        feature_fn=feature_fn,
    )


def _swin_features(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = backbone.features(x)
    x = backbone.norm(x)
    x = backbone.permute(x)
    x = backbone.avgpool(x)
    return backbone.flatten(x)
