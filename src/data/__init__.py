
from .label_encoder import UnifiedLabelEncoder
from .incremental_label_encoder import IncrementalLabelEncoder

try:
    from .tomato_dataset import TomatoDataset, create_transforms, train_val_test_split
except ModuleNotFoundError as exc:
    if exc.name != 'torchvision':
        raise
    TomatoDataset = None
    create_transforms = None
    train_val_test_split = None

try:
    from .cifar100_cil import get_cifar100_tasks
except ModuleNotFoundError as exc:
    if exc.name != 'torchvision':
        raise
    get_cifar100_tasks = None

try:
    from .finegrained_cil import (
        get_cub200_tasks,
        get_finegrained_tasks,
        get_stanford_cars_tasks,
    )
except ModuleNotFoundError as exc:
    if exc.name != 'torchvision':
        raise
    get_cub200_tasks = None
    get_finegrained_tasks = None
    get_stanford_cars_tasks = None

__all__ = [
    'UnifiedLabelEncoder',
    'IncrementalLabelEncoder',
    'TomatoDataset',
    'create_transforms',
    'train_val_test_split',
    'get_cifar100_tasks',
    'get_cub200_tasks',
    'get_finegrained_tasks',
    'get_stanford_cars_tasks',
]
