from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

try:
    from torchvision import transforms
except ModuleNotFoundError:
    transforms = None


ROOT = Path(__file__).resolve().parent.parent.parent
CUB200_ROOT = ROOT / "src" / "data" / "raw" / "CUB_200_2011"
STANFORD_CARS_ROOT = ROOT / "src" / "data" / "raw" / "stanford_cars"

DATASET_TOTAL_CLASSES = {
    "cub200": 200,
    "stanford_cars": 196,
}
DATASET_DEFAULT_N_TASKS = {
    "cub200": 10,
    "stanford_cars": 14,
}
STANFORD_CARS_SPLIT_POLICIES = (
    "official_class_folders",
    "internal_stratified_train",
    "official_train_test",
)
STANFORD_CARS_DEFAULT_SPLIT_POLICY = "official_class_folders"
STANFORD_CARS_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

if transforms is not None:
    TRAIN_TF = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )
    TEST_TF = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ]
    )
else:
    TRAIN_TF = None
    TEST_TF = None


@dataclass(frozen=True)
class RawImageRecord:
    path: Path
    raw_label: int


@dataclass(frozen=True)
class FineGrainedSample:
    path: Path
    raw_label: int
    label: int


class FineGrainedTaskDataset(Dataset):
    """Image task dataset with precomputed dense labels."""

    def __init__(self, samples: Sequence[FineGrainedSample], transform) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        image = Image.open(sample.path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(sample.label)


def _require_torchvision_transforms() -> None:
    if transforms is None:
        raise ModuleNotFoundError(
            "torchvision is required to build fine-grained task datasets, "
            "but is not installed in this Python environment"
        )


def dataset_root(dataset: str) -> Path:
    if dataset == "cub200":
        return CUB200_ROOT
    if dataset == "stanford_cars":
        return STANFORD_CARS_ROOT
    raise ValueError("dataset must be one of: cub200, stanford_cars")


def default_n_tasks(dataset: str) -> int:
    try:
        return DATASET_DEFAULT_N_TASKS[dataset]
    except KeyError as exc:
        raise ValueError("dataset must be one of: cub200, stanford_cars") from exc


def make_finegrained_class_splits(
    n_tasks: int,
    total_classes: int,
    *,
    class_order: str = "sequential",
    class_order_seed: int | None = None,
    dataset_name: str = "finegrained",
) -> List[List[int]]:
    """Split all classes into equal class-incremental tasks."""
    if n_tasks <= 0:
        raise ValueError(f"n_tasks must be positive, got {n_tasks}")
    if total_classes <= 0:
        raise ValueError(f"total_classes must be positive, got {total_classes}")
    if class_order not in ("sequential", "shuffled"):
        raise ValueError(
            f"class_order must be one of: sequential, shuffled; got {class_order}"
        )
    if total_classes % n_tasks != 0:
        raise ValueError(
            f"cannot split {total_classes} {dataset_name} classes into {n_tasks} "
            "equal tasks; choose an n_tasks value that divides the class count"
        )

    classes_per_task = total_classes // n_tasks
    if class_order == "sequential":
        ordered_classes = list(range(total_classes))
    else:
        seed = 0 if class_order_seed is None else class_order_seed
        ordered_classes = np.random.default_rng(seed).permutation(total_classes).tolist()

    return [
        ordered_classes[t * classes_per_task : (t + 1) * classes_per_task]
        for t in range(n_tasks)
    ]


def make_finegrained_dense_label_map(class_splits: List[List[int]]) -> Dict[int, int]:
    ordered = [class_id for split in class_splits for class_id in split]
    if len(set(ordered)) != len(ordered):
        raise ValueError("class_splits contain duplicate class ids")
    return {int(raw_id): dense_id for dense_id, raw_id in enumerate(ordered)}


def load_cub200_records(root: Path = CUB200_ROOT) -> Dict[str, object]:
    """Load CUB-200-2011 metadata records using official file lists only."""
    root = Path(root)
    image_paths: Dict[int, str] = {}
    class_labels: Dict[int, int] = {}
    train_flags: Dict[int, int] = {}
    class_names: Dict[int, str] = {}

    for line in (root / "images.txt").read_text(encoding="utf-8").splitlines():
        image_id, rel_path = line.split(maxsplit=1)
        image_paths[int(image_id)] = rel_path

    for line in (root / "image_class_labels.txt").read_text(encoding="utf-8").splitlines():
        image_id, class_id = line.split()
        class_labels[int(image_id)] = int(class_id) - 1

    for line in (root / "train_test_split.txt").read_text(encoding="utf-8").splitlines():
        image_id, is_train = line.split()
        train_flags[int(image_id)] = int(is_train)

    for line in (root / "classes.txt").read_text(encoding="utf-8").splitlines():
        class_id, class_name = line.split(maxsplit=1)
        class_names[int(class_id) - 1] = class_name

    image_ids = sorted(image_paths)
    if not (
        set(image_ids) == set(class_labels) == set(train_flags)
    ):
        raise ValueError("CUB metadata ids do not match across images/labels/split files")
    if sorted(class_names) != list(range(len(class_names))):
        raise ValueError("CUB class ids are not contiguous after zero-based conversion")

    train_records: List[RawImageRecord] = []
    test_records: List[RawImageRecord] = []
    missing_paths: List[Path] = []
    for image_id in image_ids:
        path = root / "images" / image_paths[image_id]
        if not path.exists():
            missing_paths.append(path)
            continue
        record = RawImageRecord(path=path, raw_label=class_labels[image_id])
        if train_flags[image_id] == 1:
            train_records.append(record)
        else:
            test_records.append(record)

    if missing_paths:
        sample = ", ".join(str(p) for p in missing_paths[:3])
        raise FileNotFoundError(f"CUB metadata references missing image files: {sample}")

    return {
        "class_names": [class_names[i] for i in sorted(class_names)],
        "train_records": train_records,
        "test_records": test_records,
        "metadata_image_count": len(image_ids),
    }


def _require_scipy_io():
    try:
        import scipy.io as sio
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "scipy is required to read Stanford Cars .mat annotations. "
            "Install scipy or use preprocessed metadata."
        ) from exc
    return sio


def _mat_scalar(value: object) -> int:
    return int(np.asarray(value).squeeze().item())


def _mat_string(value: object) -> str:
    arr = np.asarray(value).squeeze()
    if arr.shape == ():
        return str(arr.item())
    return str(arr.tolist())


def _load_stanford_cars_class_names(root: Path) -> List[str]:
    sio = _require_scipy_io()
    meta_path = root / "car_devkit" / "devkit" / "cars_meta.mat"
    class_names = sio.loadmat(meta_path)["class_names"].ravel()
    names = [_mat_string(item) for item in class_names]
    if len(names) != DATASET_TOTAL_CLASSES["stanford_cars"]:
        raise ValueError(
            f"Stanford Cars metadata expected 196 class names, got {len(names)}"
        )
    return names


def _stanford_cars_class_folder_names(root: Path) -> List[str]:
    train_dir = root / "train"
    test_dir = root / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            "Stanford Cars class-folder layout requires train/ and test/ "
            f"directories under {root}"
        )

    train_names = {path.name for path in train_dir.iterdir() if path.is_dir()}
    test_names = {path.name for path in test_dir.iterdir() if path.is_dir()}
    if train_names != test_names:
        raise ValueError(
            "Stanford Cars class-folder train/test folders do not match: "
            f"train-only={sorted(train_names - test_names)[:5]}, "
            f"test-only={sorted(test_names - train_names)[:5]}"
        )
    class_names = sorted(train_names)
    expected = DATASET_TOTAL_CLASSES["stanford_cars"]
    if len(class_names) != expected:
        raise ValueError(
            f"Stanford Cars class-folder layout expected {expected} classes, "
            f"got {len(class_names)}"
        )
    return class_names


def _load_stanford_cars_class_folder_split(
    root: Path,
    *,
    split: Literal["train", "test"],
    class_names: Sequence[str],
) -> List[RawImageRecord]:
    records: List[RawImageRecord] = []
    for raw_label, class_name in enumerate(class_names):
        class_dir = root / split / class_name
        image_paths = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in STANFORD_CARS_IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(
                f"Stanford Cars class-folder split {split}/{class_name} is empty"
            )
        records.extend(
            RawImageRecord(path=path, raw_label=raw_label)
            for path in image_paths
        )
    return records


def load_stanford_cars_class_folder_records(
    root: Path = STANFORD_CARS_ROOT,
) -> Dict[str, object]:
    """Load Stanford Cars from train/<class>/ and test/<class>/ folders."""
    root = Path(root)
    class_names = _stanford_cars_class_folder_names(root)
    train_records = _load_stanford_cars_class_folder_split(
        root,
        split="train",
        class_names=class_names,
    )
    test_records = _load_stanford_cars_class_folder_split(
        root,
        split="test",
        class_names=class_names,
    )
    return {
        "class_names": class_names,
        "train_records": train_records,
        "test_records": test_records,
        "metadata_image_count": len(train_records) + len(test_records),
        "split_seed": None,
        "split_policy": "official_class_folders",
        "official_test_labels": True,
    }


def _load_stanford_cars_annos(
    *,
    mat_path: Path,
    image_dir: Path,
    require_labels: bool,
) -> List[RawImageRecord]:
    sio = _require_scipy_io()
    annotations = sio.loadmat(mat_path)["annotations"].ravel()
    if require_labels and "class" not in annotations.dtype.names:
        raise ValueError(
            f"{mat_path} does not include class labels. "
            "The public Stanford Cars devkit omits labels for cars_test. "
            "Add labeled official test annotations, for example "
            "cars_test_annos_withlabels.mat, or use "
            "stanford_cars_split_policy='internal_stratified_train'."
        )

    records: List[RawImageRecord] = []
    missing_paths: List[Path] = []
    for annotation in annotations:
        fname = _mat_string(annotation["fname"])
        path = image_dir / fname
        if not path.exists():
            missing_paths.append(path)
            continue
        raw_label = _mat_scalar(annotation["class"]) - 1 if "class" in annotations.dtype.names else -1
        if require_labels and not (0 <= raw_label < DATASET_TOTAL_CLASSES["stanford_cars"]):
            raise ValueError(
                f"Stanford Cars annotation {fname} has label outside 1..196"
            )
        records.append(RawImageRecord(path=path, raw_label=raw_label))

    if missing_paths:
        sample = ", ".join(str(p) for p in missing_paths[:3])
        raise FileNotFoundError(
            f"Stanford Cars annotations reference missing image files: {sample}"
        )
    return records


def _stanford_cars_labeled_test_annos_path(root: Path) -> Path:
    devkit = root / "car_devkit" / "devkit"
    candidates = [
        devkit / "cars_test_annos_withlabels.mat",
        devkit / "cars_test_annos_with_labels.mat",
        devkit / "cars_test_annos.mat",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Stanford Cars test annotations were not found. Expected one of: "
        + ", ".join(str(path) for path in candidates)
    )


def _load_stanford_cars_train_records(root: Path) -> List[RawImageRecord]:
    return _load_stanford_cars_annos(
        mat_path=root / "car_devkit" / "devkit" / "cars_train_annos.mat",
        image_dir=root / "cars_train" / "cars_train",
        require_labels=True,
    )


def _load_stanford_cars_official_test_records(root: Path) -> List[RawImageRecord]:
    return _load_stanford_cars_annos(
        mat_path=_stanford_cars_labeled_test_annos_path(root),
        image_dir=root / "cars_test" / "cars_test",
        require_labels=True,
    )


def load_stanford_cars_records(
    root: Path = STANFORD_CARS_ROOT,
    *,
    split_policy: Literal[
        "official_class_folders",
        "internal_stratified_train",
        "official_train_test",
    ] = STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    split_seed: int = 42,
    train_ratio: float = 0.7,
) -> Dict[str, object]:
    """Load Stanford Cars from class folders, official .mat split, or train-only split."""
    root = Path(root)
    if split_policy not in STANFORD_CARS_SPLIT_POLICIES:
        raise ValueError(
            "split_policy must be one of: "
            + ", ".join(STANFORD_CARS_SPLIT_POLICIES)
        )

    if split_policy == "official_class_folders":
        return load_stanford_cars_class_folder_records(root)

    grouped: Dict[int, List[RawImageRecord]] = {}
    train_source_records = _load_stanford_cars_train_records(root)
    if split_policy == "official_train_test":
        test_records = _load_stanford_cars_official_test_records(root)
        all_records = train_source_records + test_records
        if sorted({record.raw_label for record in all_records}) != list(
            range(DATASET_TOTAL_CLASSES["stanford_cars"])
        ):
            raise ValueError("Stanford Cars official split does not cover all 196 classes")
        return {
            "class_names": _load_stanford_cars_class_names(root),
            "train_records": train_source_records,
            "test_records": test_records,
            "metadata_image_count": len(all_records),
            "split_seed": None,
            "split_policy": "official_train_test",
            "official_test_labels": True,
        }

    for record in train_source_records:
        grouped.setdefault(record.raw_label, []).append(record)
    if sorted(grouped) != list(range(DATASET_TOTAL_CLASSES["stanford_cars"])):
        raise ValueError("Stanford Cars labeled train set does not cover all 196 classes")

    rng = random.Random(split_seed)
    train_records: List[RawImageRecord] = []
    test_records: List[RawImageRecord] = []
    for raw_label in sorted(grouped):
        records = list(grouped[raw_label])
        rng.shuffle(records)
        n = len(records)
        n_test = max(1, int(round(n * (1.0 - train_ratio))))
        n_test = min(n - 1, n_test)
        test_records.extend(records[:n_test])
        train_records.extend(records[n_test:])

    return {
        "class_names": _load_stanford_cars_class_names(root),
        "train_records": train_records,
        "test_records": test_records,
        "metadata_image_count": len(train_source_records),
        "split_seed": split_seed,
        "split_policy": f"internal_stratified_train{train_ratio:.2f}",
        "official_test_labels": False,
    }


def _build_tasks(
    *,
    train_records: Sequence[RawImageRecord],
    test_records: Sequence[RawImageRecord],
    class_names: Sequence[str],
    n_tasks: int,
    class_order: str,
    class_order_seed: int | None,
    label_mode: Literal["dense", "raw"],
    dataset_name: str,
) -> List[Dict]:
    if label_mode not in ("dense", "raw"):
        raise ValueError(f"label_mode must be one of: dense, raw; got {label_mode}")

    total_classes = len(class_names)
    class_splits = make_finegrained_class_splits(
        n_tasks=n_tasks,
        total_classes=total_classes,
        class_order=class_order,
        class_order_seed=class_order_seed,
        dataset_name=dataset_name,
    )
    dense_label_map = make_finegrained_dense_label_map(class_splits)
    train_by_class: Dict[int, List[RawImageRecord]] = {i: [] for i in range(total_classes)}
    test_by_class: Dict[int, List[RawImageRecord]] = {i: [] for i in range(total_classes)}

    for record in train_records:
        train_by_class[record.raw_label].append(record)
    for record in test_records:
        test_by_class[record.raw_label].append(record)

    tasks = []
    for task_idx, raw_cls_ids in enumerate(class_splits):
        def convert(records: Sequence[RawImageRecord]) -> List[FineGrainedSample]:
            samples = []
            for record in records:
                label = (
                    dense_label_map[int(record.raw_label)]
                    if label_mode == "dense"
                    else int(record.raw_label)
                )
                samples.append(
                    FineGrainedSample(
                        path=record.path,
                        raw_label=int(record.raw_label),
                        label=label,
                    )
                )
            return samples

        train_samples = convert(
            [
                record
                for raw_label in raw_cls_ids
                for record in train_by_class[raw_label]
            ]
        )
        test_samples = convert(
            [
                record
                for raw_label in raw_cls_ids
                for record in test_by_class[raw_label]
            ]
        )
        class_ids = (
            [dense_label_map[int(class_id)] for class_id in raw_cls_ids]
            if label_mode == "dense"
            else list(raw_cls_ids)
        )
        if not train_samples or not test_samples:
            raise ValueError(
                f"{dataset_name} task {task_idx} has an empty train or test split"
            )

        tasks.append(
            {
                "task_idx": task_idx,
                "class_ids": class_ids,
                "raw_class_ids": list(raw_cls_ids),
                "class_names": [class_names[class_id] for class_id in raw_cls_ids],
                "train_ds": FineGrainedTaskDataset(train_samples, TRAIN_TF),
                "test_ds": FineGrainedTaskDataset(test_samples, TEST_TF),
            }
        )

    return tasks


def get_cub200_tasks(
    root: Path = CUB200_ROOT,
    n_tasks: int = DATASET_DEFAULT_N_TASKS["cub200"],
    *,
    class_order: str = "sequential",
    class_order_seed: int | None = None,
    label_mode: Literal["dense", "raw"] = "dense",
) -> List[Dict]:
    _require_torchvision_transforms()
    records = load_cub200_records(root)
    return _build_tasks(
        train_records=records["train_records"],
        test_records=records["test_records"],
        class_names=records["class_names"],
        n_tasks=n_tasks,
        class_order=class_order,
        class_order_seed=class_order_seed,
        label_mode=label_mode,
        dataset_name="cub200",
    )


def get_stanford_cars_tasks(
    root: Path = STANFORD_CARS_ROOT,
    n_tasks: int = DATASET_DEFAULT_N_TASKS["stanford_cars"],
    *,
    class_order: str = "sequential",
    class_order_seed: int | None = None,
    split_policy: Literal[
        "official_class_folders",
        "internal_stratified_train",
        "official_train_test",
    ] = STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    split_seed: int = 42,
    label_mode: Literal["dense", "raw"] = "dense",
) -> List[Dict]:
    _require_torchvision_transforms()
    records = load_stanford_cars_records(
        root,
        split_policy=split_policy,
        split_seed=split_seed,
    )
    return _build_tasks(
        train_records=records["train_records"],
        test_records=records["test_records"],
        class_names=records["class_names"],
        n_tasks=n_tasks,
        class_order=class_order,
        class_order_seed=class_order_seed,
        label_mode=label_mode,
        dataset_name="stanford_cars",
    )


def get_finegrained_tasks(
    dataset: str,
    *,
    root: Path | None = None,
    n_tasks: int | None = None,
    class_order: str = "sequential",
    class_order_seed: int | None = None,
    stanford_cars_split_policy: Literal[
        "official_class_folders",
        "internal_stratified_train",
        "official_train_test",
    ] = STANFORD_CARS_DEFAULT_SPLIT_POLICY,
    split_seed: int = 42,
    label_mode: Literal["dense", "raw"] = "dense",
) -> List[Dict]:
    if dataset == "cub200":
        return get_cub200_tasks(
            root=CUB200_ROOT if root is None else root,
            n_tasks=default_n_tasks(dataset) if n_tasks is None else n_tasks,
            class_order=class_order,
            class_order_seed=class_order_seed,
            label_mode=label_mode,
        )
    if dataset == "stanford_cars":
        return get_stanford_cars_tasks(
            root=STANFORD_CARS_ROOT if root is None else root,
            n_tasks=default_n_tasks(dataset) if n_tasks is None else n_tasks,
            class_order=class_order,
            class_order_seed=class_order_seed,
            split_policy=stanford_cars_split_policy,
            split_seed=split_seed,
            label_mode=label_mode,
        )
    raise ValueError("dataset must be one of: cub200, stanford_cars")
