
import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.sgfr_buffer import SGFRBuffer
from src.models.convnext_model import TomatoConvNeXt
from src.data.incremental_label_encoder import IncrementalLabelEncoder
from src.trainers.sgfr_leafnet_trainer import LEAFNET_ROOT, TEST_TF, IMG_SIZE


def extract_features_batch(
    model: torch.nn.Module,
    image_paths: List[Path],
    transform,
    device: str = 'cpu',
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    features_list = []
    labels_list = []

    batch_images = []
    batch_labels = []

    for i, img_path in enumerate(image_paths):
        try:
            img = Image.open(img_path).convert('RGB')
            img_t = transform(img)
            batch_images.append(img_t)
            batch_labels.append(i)
        except Exception as e:
            print(f"Skipping {img_path}: {e}")
            continue

        if len(batch_images) >= batch_size:
            with torch.no_grad():
                batch = torch.stack(batch_images).to(device)
                feats = model(batch)  # [B, 768]
                features_list.append(feats.cpu().numpy())
                labels_list.extend(batch_labels)
            batch_images = []
            batch_labels = []

    if batch_images:
        with torch.no_grad():
            batch = torch.stack(batch_images).to(device)
            feats = model(batch)
            features_list.append(feats.cpu().numpy())
            labels_list.extend(batch_labels)

    if not features_list:
        return np.array([]), np.array([])

    return np.vstack(features_list), np.array(labels_list)


def collect_class_images(
    class_prefix: str,
    root: Path,
    max_samples: int = 1000,
) -> List[Path]:
    images = []
    for img_path in root.rglob(f"{class_prefix}*"):
        if img_path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            images.append(img_path)
            if len(images) >= max_samples:
                break
    return images[:max_samples]


def get_buffer_features(
    buffer: SGFRBuffer,
    class_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if class_id not in buffer.buffer:
        return np.array([]), np.array([])

    data = buffer.buffer[class_id]
    features = data['features'].numpy()
    labels = data['labels'].numpy()
    return features, labels


def plot_tsne_comparison(
    all_features: Dict[str, np.ndarray],
    all_labels: Dict[str, np.ndarray],
    output: Path,
    title: str = "t-SNE: Buffer Strategy Comparison",
):
    all_feats = []
    all_lbls = []
    strat_names = []

    for strat, feats in all_features.items():
        if len(feats) > 0:
            all_feats.append(feats)
            all_lbls.append(all_labels[strat] + len(strat_names) * 100)
            strat_names.append(strat)

    if not all_feats:
        print("No features to plot")
        return

    X = np.vstack(all_feats)
    y = np.concatenate(all_lbls)

    # t-SNE
    print(f"Running t-SNE on {len(X)} samples...")
    tsne = TSNE(n_components=2, perplexity=min(30, len(X) // 4), random_state=42, n_iter=1000)
    X_tsne = tsne.fit_transform(X)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = plt.cm.tab20(np.linspace(0, 1, 20))

    offset = 0
    for strat_idx, strat in enumerate(strat_names):
        mask = (y >= strat_idx * 100) & (y < (strat_idx + 1) * 100)
        n_classes = len(np.unique(y[mask]))

        for cls_idx, cls in enumerate(np.unique(y[mask])):
            cls_mask = y[mask] == cls
            ax.scatter(
                X_tsne[mask][cls_mask, 0],
                X_tsne[mask][cls_mask, 1],
                c=[colors[cls_idx % 20]],
                label=f"{strat}_{cls - strat_idx * 100}",
                alpha=0.6,
                s=30,
            )

    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches='tight')
    print(f"Saved to {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--strategies', nargs='+', default=['sgfr', 'random', 'kcenter'])
    parser.add_argument('--classes', nargs='+', default=['Tomato__Bacterial_Spot', 'Tomato__Early_Blight'])
    parser.add_argument('--n-samples', type=int, default=500, help='Max samples per class')
    parser.add_argument('--budget', type=int, default=50, help='Buffer budget per class')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports' / 'plots' / 'tsne_buffer_comparison.png')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--checkpoint', type=Path, help='Path to SGFR checkpoint with buffer')
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.checkpoint:
        print(f"Loading buffer from {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        buffer = ckpt.get('buffer', ckpt.get('sgfr_buffer'))
        if buffer is None:
            print("Checkpoint doesn't contain buffer!")
            return
    else:
        print("No checkpoint provided. Using dummy buffer for demonstration.")
        print("Run a training experiment first to get a real buffer.")
        return

    all_features = {}
    all_labels = {}

    print("Collecting buffer features...")
    for class_id in list(buffer.buffer.keys())[:5]:
        feats, labels = get_buffer_features(buffer, class_id)
        if len(feats) > 0:
            all_features[f'class_{class_id}'] = feats
            all_labels[f'class_{class_id}'] = labels

    if all_features:
        plot_tsne_comparison(all_features, all_labels, args.output)
    else:
        print("No buffer data found")


if __name__ == '__main__':
    main()
