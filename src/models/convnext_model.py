
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ConvNextForImageClassification, ConvNextConfig
from typing import Optional, List


class CosineClassifier(nn.Module):

    def __init__(self, in_features: int, num_classes: int, scale: float = 20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        self.scale  = scale
        nn.init.xavier_uniform_(self.weight)

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x.float(), dim=1)          # [B, D]
        w_norm = F.normalize(self.weight.float(), dim=1) # [C, D]
        return self.scale * (x_norm @ w_norm.t())        # [B, C]


class SpectralClassifier(nn.Module):

    def __init__(self, in_features: int, num_classes: int, k_star: int = 5):
        super().__init__()
        self._in_features = in_features
        self._num_classes = num_classes
        self.k_star       = k_star

        self.gamma = nn.Parameter(torch.empty(num_classes, k_star))
        self.bias  = nn.Parameter(torch.zeros(num_classes))
        nn.init.xavier_uniform_(self.gamma, gain=0.1)

        self.register_buffer('bases',     torch.zeros(num_classes, in_features, k_star))
        self.register_buffer('basis_set', torch.zeros(num_classes, dtype=torch.bool))

    @property
    def in_features(self) -> int:
        return self._in_features

    @property
    def out_features(self) -> int:
        return self._num_classes

    @property
    def weight(self) -> torch.Tensor:
        # [C, D, k] @ [C, k, 1] -> [C, D, 1] -> [C, D]
        return (self.bases @ self.gamma.unsqueeze(-1)).squeeze(-1)

    def set_basis(self, class_id: int, V_k: torch.Tensor) -> None:
        if V_k.shape != (self._in_features, self.k_star):
            raise ValueError(
                f'V_k shape mismatch: expected ({self._in_features}, {self.k_star}), '
                f'got {tuple(V_k.shape)}'
            )
        with torch.no_grad():
            self.bases[class_id].copy_(V_k.to(self.bases.device, self.bases.dtype))
            self.basis_set[class_id] = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bases = self.bases.to(x.dtype)
        gamma = self.gamma.to(x.dtype)
        proj   = torch.einsum('bd,cdk->bck', x, bases)    # [B, C, k]
        logits = torch.einsum('bck,ck->bc', proj, gamma)   # [B, C]
        logits = logits + self.bias.to(x.dtype)            # [B, C]
        return logits


class TomatoConvNeXt(nn.Module):

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        drop_path_rate: float = 0.1,
        freeze_backbone: bool = False,
        cosine_head: bool = False,
        cosine_scale: float = 20.0,
        spectral_head: bool = False,
        spectral_k_star: int = 5,
    ):
        super().__init__()

        self.num_classes      = num_classes
        self._spectral_head   = spectral_head
        self._spectral_k_star = spectral_k_star

        if pretrained:
            import os
            _offline = os.environ.get('TRANSFORMERS_OFFLINE', '0') == '1'
            try:
                self.model = ConvNextForImageClassification.from_pretrained(
                    "facebook/convnext-tiny-224",
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True,
                    local_files_only=_offline,
                )
            except OSError:
                self.model = ConvNextForImageClassification.from_pretrained(
                    "facebook/convnext-tiny-224",
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True,
                    local_files_only=True,
                )
            print("[OK] Загружены ImageNet pretrained веса: facebook/convnext-tiny-224")
        else:
            config = ConvNextConfig(
                num_labels=num_classes,
                drop_path_rate=drop_path_rate
            )
            self.model = ConvNextForImageClassification(config)
            print("[OK] Создан ConvNeXt Tiny без pretrained весов")

        if cosine_head:
            in_f = self.model.classifier.in_features
            self.model.classifier = CosineClassifier(in_f, num_classes, scale=cosine_scale)
            print(f"[OK] Cosine classifier (scale={cosine_scale}): {in_f}->{num_classes}")

        if getattr(self, '_spectral_head', False):
            in_f = self.model.classifier.in_features
            self.model.classifier = SpectralClassifier(
                in_f, num_classes, k_star=self._spectral_k_star,
            )
            print(f"[OK] Spectral classifier (k_star={self._spectral_k_star}): "
                  f"{in_f}->{num_classes} ({self._spectral_k_star} params/class)")

        if freeze_backbone:
            self._freeze_backbone()
            print("[OK] Backbone заморожен (только classifier обучается)")

    def _freeze_backbone(self):
        for param in self.model.convnext.parameters():
            param.requires_grad = False

        for param in self.model.classifier.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.model(x)
        return outputs.logits

    def get_num_params(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params
        }

    def unfreeze_backbone(self, num_stages: Optional[int] = None):
        if num_stages is None:
            for param in self.model.parameters():
                param.requires_grad = True
            print("[OK] Весь backbone разморожен")
        else:
            total_stages = 4
            stages_to_unfreeze = list(range(total_stages - num_stages, total_stages))

            for stage_idx in stages_to_unfreeze:
                stage = self.model.convnext.encoder.stages[stage_idx]
                for param in stage.parameters():
                    param.requires_grad = True

            print(f"[OK] Разморожены последние {num_stages} стадии backbone (stages {stages_to_unfreeze})")


def expand_classifier_head(model: 'TomatoConvNeXt', n_new_classes: int) -> None:
    if n_new_classes <= 0:
        return

    old_head    = model.model.classifier
    n_old       = old_head.out_features
    n_total     = n_old + n_new_classes
    in_features = old_head.in_features

    if isinstance(old_head, SpectralClassifier):
        new_head = SpectralClassifier(in_features, n_total, k_star=old_head.k_star)
        with torch.no_grad():
            new_head.gamma.data[:n_old]     = old_head.gamma.data.clone()
            new_head.bias.data[:n_old]      = old_head.bias.data.clone()
            new_head.bases[:n_old]          = old_head.bases[:n_old].clone()
            new_head.basis_set[:n_old]      = old_head.basis_set[:n_old].clone()
            nn.init.xavier_uniform_(new_head.gamma.data[n_old:], gain=0.1)
            nn.init.zeros_(new_head.bias.data[n_old:])
        device = old_head.gamma.device
    elif isinstance(old_head, CosineClassifier):
        new_head = CosineClassifier(in_features, n_total, scale=old_head.scale)
        with torch.no_grad():
            new_head.weight.data[:n_old] = old_head.weight.data.clone()
            nn.init.xavier_uniform_(new_head.weight.data[n_old:])
        device = old_head.weight.device
    else:
        new_head = nn.Linear(in_features, n_total)
        with torch.no_grad():
            new_head.weight.data[:n_old] = old_head.weight.data.clone()
            new_head.bias.data[:n_old]   = old_head.bias.data.clone()
            nn.init.xavier_uniform_(new_head.weight.data[n_old:], gain=0.1)
            nn.init.zeros_(new_head.bias.data[n_old:])
        device = old_head.weight.device

    model.model.classifier = new_head.to(device)
    model.num_classes = n_total

    print(f"[OK] Classifier head расширен: {n_old} -> {n_total} классов "
          f"(+{n_new_classes} новых)")


def get_task_classes_mask(n_total: int, task_class_ids: List[int],
                           device: str = 'cpu') -> torch.Tensor:
    mask = torch.zeros(n_total, dtype=torch.bool, device=device)
    mask[task_class_ids] = True
    return mask


def create_model(
    num_classes: int,
    pretrained: bool = True,
    drop_path_rate: float = 0.1,
    device: str = "xpu"
) -> TomatoConvNeXt:
    model = TomatoConvNeXt(
        num_classes=num_classes,
        pretrained=pretrained,
        drop_path_rate=drop_path_rate
    )

    model = model.to(device)

    params_info = model.get_num_params()
    print(f"\n[OK] Модель создана:")
    print(f"  - Классов: {num_classes}")
    print(f"  - Всего параметров: {params_info['total']:,}")
    print(f"  - Обучаемых: {params_info['trainable']:,}")
    print(f"  - Замороженных: {params_info['frozen']:,}")
    print(f"  - Устройство: {device}")

    return model
