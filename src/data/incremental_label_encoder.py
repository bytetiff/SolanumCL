"""Incremental class-label encoder for class-incremental learning.

Unlike a global label encoder, this encoder does not require knowing all
classes in advance. Each call to ``fit_new`` registers the classes that are
available for the current task and records the task-to-class mapping.

Set ``normalize=False`` when every raw class name should be treated as a
separate label.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


_CLASS_MAPPING: Dict[str, str] = {
    # PlantVillage canonical names.
    "Tomato_Bacterial_spot": "Tomato_Bacterial_spot",
    "Tomato_Early_blight": "Tomato_Early_blight",
    "Tomato_healthy": "Tomato_healthy",
    "Tomato_Late_blight": "Tomato_Late_blight",
    "Tomato_Leaf_Mold": "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot": "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus": "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    # PlantDoc aliases mapped to the same disease labels.
    "Tomato Early blight leaf": "Tomato_Early_blight",
    "Tomato leaf": "Tomato_healthy",
    "Tomato leaf bacterial spot": "Tomato_Bacterial_spot",
    "Tomato leaf late blight": "Tomato_Late_blight",
    "Tomato leaf mosaic virus": "Tomato__Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato mold leaf": "Tomato_Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato_Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato_Spider_mites_Two_spotted_spider_mite",
    # TomatoVillage aliases.
    "Early_blight": "Tomato_Early_blight",
    "Healthy": "Tomato_healthy",
    "Late_blight": "Tomato_Late_blight",
    "Leaf Miner": "Tomato_Leaf_Miner",
    "Magnesium Deficiency": "Tomato_Magnesium_Deficiency",
    "Nitrogen Deficiency": "Tomato_Nitrogen_Deficiency",
    "Pottassium Deficiency": "Tomato_Potassium_Deficiency",
    "Spotted Wilt Virus": "Tomato_Spotted_Wilt_Virus",
}


class IncrementalLabelEncoder:
    """Register class labels task by task and keep stable integer IDs."""

    def __init__(self, normalize: bool = True):
        self.normalize = normalize
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self.num_classes: int = 0
        self.task_class_ids: List[List[int]] = []

    def _normalize(self, name: str) -> str:
        if not self.normalize:
            return name
        return _CLASS_MAPPING.get(name, name)

    def fit_new(self, class_names: List[str]) -> List[int]:
        """Register task classes and return their global class IDs."""
        task_ids: List[int] = []
        newly_added: List[int] = []

        for name in sorted(set(class_names)):
            normalized = self._normalize(name)
            if normalized not in self.class_to_idx:
                idx = self.num_classes
                self.class_to_idx[normalized] = idx
                self.idx_to_class[idx] = normalized
                self.num_classes += 1
                newly_added.append(idx)
            task_ids.append(self.class_to_idx[normalized])

        self.task_class_ids.append(sorted(set(task_ids)))

        n_new = len(newly_added)
        n_known = len(set(task_ids)) - n_new
        print(
            f"[IncrementalLE] fit_new(): +{n_new} new, "
            f"{n_known} known -> total {self.num_classes} classes"
        )
        if newly_added:
            for idx in newly_added:
                print(f"  [{idx}] {self.idx_to_class[idx]}")

        return sorted(set(task_ids))

    def n_new_for_last_task(self) -> int:
        """Return the number of labels introduced by the last task."""
        if not self.task_class_ids:
            return 0
        last = set(self.task_class_ids[-1])
        previous = set(idx for task in self.task_class_ids[:-1] for idx in task)
        return len(last - previous)

    def transform(self, class_name: str) -> int:
        """Map a registered class name to its global integer ID."""
        normalized = self._normalize(class_name)
        if normalized not in self.class_to_idx:
            raise ValueError(
                f"Class is not registered: '{class_name}' "
                f"(normalized: '{normalized}'). Call fit_new() first."
            )
        return self.class_to_idx[normalized]

    def inverse_transform(self, idx: int) -> str:
        if idx not in self.idx_to_class:
            raise ValueError(f"Unknown class index: {idx}")
        return self.idx_to_class[idx]

    def get_task_classes(self, task_id: int) -> List[int]:
        """Return global class IDs registered for a task."""
        if task_id >= len(self.task_class_ids):
            raise IndexError(f"Task {task_id} has not been registered")
        return self.task_class_ids[task_id]

    def get_all_known_classes(self) -> List[int]:
        """Return all currently registered global class IDs."""
        return list(range(self.num_classes))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "normalize": self.normalize,
            "class_to_idx": self.class_to_idx,
            "idx_to_class": {str(k): v for k, v in self.idx_to_class.items()},
            "num_classes": self.num_classes,
            "task_class_ids": self.task_class_ids,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[IncrementalLE] Saved: {path} ({self.num_classes} classes)")

    @classmethod
    def load(cls, path: Path) -> "IncrementalLabelEncoder":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        enc = cls(normalize=data.get("normalize", True))
        enc.class_to_idx = data["class_to_idx"]
        enc.idx_to_class = {int(k): v for k, v in data["idx_to_class"].items()}
        enc.num_classes = data["num_classes"]
        enc.task_class_ids = data["task_class_ids"]
        print(
            f"[IncrementalLE] Loaded: {path} "
            f"({enc.num_classes} classes, {len(enc.task_class_ids)} tasks)"
        )
        return enc

    def __repr__(self) -> str:
        return (
            "IncrementalLabelEncoder("
            f"num_classes={self.num_classes}, "
            f"tasks={len(self.task_class_ids)})"
        )
