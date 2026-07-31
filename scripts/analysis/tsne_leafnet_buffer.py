
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.convnext_model import TomatoConvNeXt
from src.models.sgfr_buffer import SGFRBuffer, compute_budgets_proportional
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.sgfr_leafnet_trainer import (
    LEAFNET_ROOT, TRAIN_TF, TEST_TF, IMG_SIZE, IMG_RESIZE, _SPLIT
)

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)

_IMG_EXTS = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}


def load_checkpoint(path: Path, device: str = 'cpu') -> nn.Module:
    print(f"Loading checkpoint: {path}")
    ckpt = torch.load(path, map_location=device)

    state_dict = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
    num_classes = None
    for key in state_dict.keys():
        if 'classifier.weight' in key:
            num_classes = state_dict[key].shape[0]
            break

    if num_classes is None:
        num_classes = 25  # Fallback

    print(f"Detected {num_classes} classes in checkpoint")

    model = TomatoConvNeXt(num_classes=num_classes)

    state_dict_filtered = {k: v for k, v in state_dict.items() if 'classifier' not in k}

    model.load_state_dict(state_dict_filtered, strict=False)
    model.eval()
    return model.to(device)


def collect_class_images(
    class_prefix: str,
    root: Path,
    max_samples: int = 500,
) -> List[Path]:
    images = []
    for class_folder in root.iterdir():
        if class_folder.name.startswith(class_prefix) and class_folder.is_dir():
            for img_path in class_folder.iterdir():
                if img_path.suffix.lower() in _IMG_EXTS:
                    images.append(img_path)
                    if len(images) >= max_samples:
                        return images[:max_samples]
    return images[:max_samples]


def extract_features(
    model: nn.Module,
    image_paths: List[Path],
    transform,
    device: str = 'cpu',
    batch_size: int = 32,
) -> Tuple[np.ndarray, List[Path]]:
    model.eval()
    features_list = []
    valid_paths = []

    batch_images = []
    batch_paths = []

    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert('RGB')
            img_t = transform(img)
            batch_images.append(img_t)
            batch_paths.append(img_path)
        except Exception as e:
            print(f"Skipping {img_path}: {e}")
            continue

        if len(batch_images) >= batch_size:
            with torch.no_grad():
                batch = torch.stack(batch_images).to(device)
                outputs = model.model(batch, output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]  # [B, 7, 7, 768]
                feats = last_hidden.mean(dim=(1, 2))  # [B, 768]
                features_list.append(feats.cpu().numpy())
                valid_paths.extend(batch_paths)
            batch_images = []
            batch_paths = []

    if batch_images:
        with torch.no_grad():
            batch = torch.stack(batch_images).to(device)
            outputs = model.model(batch, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            feats = last_hidden.mean(dim=(1, 2))
            features_list.append(feats.cpu().numpy())
            valid_paths.extend(batch_paths)

    if not features_list:
        return np.array([]), []

    return np.vstack(features_list), valid_paths


def get_features_for_classes(
    model: nn.Module,
    class_prefixes: List[str],
    root: Path,
    transform,
    device: str,
    max_per_class: int = 500,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    features_by_class = {}

    for prefix in class_prefixes:
        print(f"Collecting {prefix}...")
        images = collect_class_images(prefix, root, max_per_class)
        print(f"  Found {len(images)} images")

        if len(images) == 0:
            continue

        feats, valid_paths = extract_features(model, images, transform, device)
        labels = np.arange(len(feats))

        features_by_class[prefix] = (feats, labels)
        print(f"  Extracted {len(feats)} features, shape {feats.shape}")

    return features_by_class


def build_buffers_and_visualize(
    features_by_class: Dict[str, Tuple[np.ndarray, np.ndarray]],
    strategies: List[str],
    budget: int,
    output: Path,
):
    all_strat_features = {}
    all_strat_labels = {}

    for strategy in strategies:
        print(f"Building buffer: {strategy}")

        buffer = SGFRBuffer(
            budget_per_class=budget,
            strategy=strategy,
            balance='uniform',
        )

        class_id = 0
        all_features_list = []
        all_labels_list = []

        for class_prefix, (feats, labels) in features_by_class.items():
            if len(feats) < 2:
                continue

            buffer.build_and_store(
                class_id=class_id,
                features=torch.from_numpy(feats),
                labels=torch.zeros(len(feats), dtype=torch.long),
                k_star=5,
            )

            if class_id in buffer.buffer:
                buf_feats = buffer.buffer[class_id]['features'].numpy()
                all_features_list.append(buf_feats)
                all_labels_list.append(np.full(len(buf_feats), class_id))

            class_id += 1

        if all_features_list:
            all_strat_features[strategy] = np.vstack(all_features_list)
            all_strat_labels[strategy] = np.concatenate(all_labels_list)

    if not all_strat_features:
        print("No features to visualize")
        return

    X = np.vstack(list(all_strat_features.values()))
    y = np.concatenate(list(all_strat_labels.values()))

    print(f"Total samples for t-SNE: {len(X)}")

    # t-SNE
    print("Running t-SNE...")
    tsne = TSNE(n_components=2, perplexity=min(30, len(X) // 4), random_state=42, max_iter=1000)
    X_tsne = tsne.fit_transform(X)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))

    colors = plt.cm.Set1(np.linspace(0, 1, len(strategies)))

    offset = 0
    class_names = list(features_by_class.keys())

    for strat_idx, strategy in enumerate(strategies):
        n_samples = len(all_strat_features[strategy])
        ax.scatter(
            X_tsne[offset:offset+n_samples, 0],
            X_tsne[offset:offset+n_samples, 1],
            c=[colors[strat_idx]],
            label=f'{strategy} ({n_samples})',
            alpha=0.7,
            s=50,
            edgecolors='black',
            linewidths=0.5,
        )
        offset += n_samples

    ax.set_title(f"t-SNE: Buffer Strategies (budget={budget})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    print(f"Saved to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', nargs='+', default=['Tomato__Healthy', 'Tomato__Bacterial_Spot', 'Potato__Healthy', 'Pepper__Healthy'])
    parser.add_argument('--budget', type=int, default=50)
    parser.add_argument('--strategies', nargs='+', default=['sgfr', 'random', 'kcenter'])
    parser.add_argument('--max-per-class', type=int, default=300)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints' / 'stage1_tomato_leafnet' / 'stage1_tomato_leafnet_best.pth')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports' / 'plots' / 'tsne_leafnet_buffer.png')
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    model = load_checkpoint(args.checkpoint, args.device)

    features_by_class = get_features_for_classes(
        model, args.classes, LEAFNET_ROOT, TEST_TF, args.device, args.max_per_class
    )

    if not features_by_class:
        print("No features extracted!")
        return

    build_buffers_and_visualize(features_by_class, args.strategies, args.budget, args.output)


if __name__ == '__main__':
    main()