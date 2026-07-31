
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
import numpy as np
import torch


class UnifiedLabelEncoder:

    def __init__(self):
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self.num_classes: int = 0

        self.class_mapping = self._create_class_mapping()

    def _create_class_mapping(self) -> Dict[str, str]:
        mapping = {}

        plantvillage_classes = [
            "Tomato_Bacterial_spot",
            "Tomato_Early_blight",
            "Tomato_healthy",
            "Tomato_Late_blight",
            "Tomato_Leaf_Mold",
            "Tomato_Septoria_leaf_spot",
            "Tomato_Spider_mites_Two_spotted_spider_mite",
            "Tomato__Target_Spot",
            "Tomato__Tomato_mosaic_virus",
            "Tomato__Tomato_YellowLeaf__Curl_Virus"
        ]

        for cls in plantvillage_classes:
            mapping[cls] = cls

        mapping["Tomato Early blight leaf"] = "Tomato_Early_blight"
        mapping["Tomato leaf"] = "Tomato_healthy"
        mapping["Tomato leaf bacterial spot"] = "Tomato_Bacterial_spot"
        mapping["Tomato leaf late blight"] = "Tomato_Late_blight"
        mapping["Tomato leaf mosaic virus"] = "Tomato__Tomato_mosaic_virus"
        mapping["Tomato leaf yellow virus"] = "Tomato__Tomato_YellowLeaf__Curl_Virus"
        mapping["Tomato mold leaf"] = "Tomato_Leaf_Mold"
        mapping["Tomato Septoria leaf spot"] = "Tomato_Septoria_leaf_spot"
        mapping["Tomato two spotted spider mites leaf"] = "Tomato_Spider_mites_Two_spotted_spider_mite"

        mapping["Early_blight"] = "Tomato_Early_blight"
        mapping["Healthy"] = "Tomato_healthy"
        mapping["Late_blight"] = "Tomato_Late_blight"
        mapping["Leaf Miner"] = "Tomato_Leaf_Miner"
        mapping["Magnesium Deficiency"] = "Tomato_Magnesium_Deficiency"
        mapping["Nitrogen Deficiency"] = "Tomato_Nitrogen_Deficiency"
        mapping["Pottassium Deficiency"] = "Tomato_Potassium_Deficiency"
        mapping["Spotted Wilt Virus"] = "Tomato_Spotted_Wilt_Virus"

        return mapping

    def fit(self, all_classes: List[str]) -> 'UnifiedLabelEncoder':
        normalized_classes = set()
        for cls in all_classes:
            normalized = self.class_mapping.get(cls, cls)
            normalized_classes.add(normalized)

        sorted_classes = sorted(normalized_classes)

        self.class_to_idx = {cls: idx for idx, cls in enumerate(sorted_classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        self.num_classes = len(sorted_classes)

        print(f"[OK] Unified Label Encoder создан:")
        print(f"  - Всего классов: {self.num_classes}")
        print(f"  - Классы: {sorted_classes}")

        return self

    def transform(self, class_name: str) -> int:
        normalized = self.class_mapping.get(class_name, class_name)

        if normalized not in self.class_to_idx:
            raise ValueError(f"Неизвестный класс: {class_name} (normalized: {normalized})")

        return self.class_to_idx[normalized]

    def inverse_transform(self, idx: int) -> str:
        if idx not in self.idx_to_class:
            raise ValueError(f"Неизвестный индекс: {idx}")

        return self.idx_to_class[idx]

    def get_dataset_mask(self, dataset_classes: List[str]) -> torch.Tensor:
        mask = torch.zeros(self.num_classes, dtype=torch.bool)

        for cls in dataset_classes:
            normalized = self.class_mapping.get(cls, cls)
            if normalized in self.class_to_idx:
                idx = self.class_to_idx[normalized]
                mask[idx] = True

        return mask

    def save(self, path: Path):
        data = {
            'class_to_idx': self.class_to_idx,
            'idx_to_class': {str(k): v for k, v in self.idx_to_class.items()},
            'num_classes': self.num_classes,
            'class_mapping': self.class_mapping
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print(f"[OK] Label encoder сохранен: {path}")

    def load(self, path: Path) -> 'UnifiedLabelEncoder':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.class_to_idx = data['class_to_idx']
        self.idx_to_class = {int(k): v for k, v in data['idx_to_class'].items()}
        self.num_classes = data['num_classes']
        self.class_mapping = data.get('class_mapping', {})

        print(f"[OK] Label encoder загружен: {path}")
        print(f"  - Классов: {self.num_classes}")

        return self

    def get_class_weights(
        self,
        class_counts: Dict[str, int],
        method: str = 'inverse'
    ) -> torch.Tensor:
        weights = torch.ones(self.num_classes)

        normalized_counts = {}
        for cls_name, count in class_counts.items():
            normalized = self.class_mapping.get(cls_name, cls_name)
            normalized_counts[normalized] = normalized_counts.get(normalized, 0) + count

        if method == 'inverse':
            total = sum(normalized_counts.values())
            for cls_name, count in normalized_counts.items():
                idx = self.class_to_idx[cls_name]
                weights[idx] = total / (count * self.num_classes)

        elif method == 'sqrt_inverse':
            total = sum(normalized_counts.values())
            for cls_name, count in normalized_counts.items():
                idx = self.class_to_idx[cls_name]
                weights[idx] = np.sqrt(total / (count * self.num_classes))

        elif method == 'effective_num':
            beta = 0.9999
            for cls_name, count in normalized_counts.items():
                idx = self.class_to_idx[cls_name]
                effective_num = (1 - beta**count) / (1 - beta)
                weights[idx] = 1.0 / effective_num

            weights = weights / weights.sum() * self.num_classes

        return weights
