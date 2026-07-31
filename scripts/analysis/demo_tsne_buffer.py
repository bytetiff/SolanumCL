
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def generate_synthetic_class(mean: np.ndarray, cov: np.ndarray, n: int, rank: int = 5):
    basis = np.random.randn(rank, len(mean))
    basis = basis / np.linalg.norm(basis, axis=1, keepdims=True)

    svals = np.array([1.0, 0.8, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.18,
                      0.15, 0.13, 0.11, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03,
                      0.025, 0.02, 0.018, 0.015, 0.013, 0.011, 0.01, 0.009, 0.008, 0.007])

    z = np.random.randn(n, rank) * svals[:rank]
    data = z @ basis + mean
    return data


def greedy_sgfr_selection(features: np.ndarray, budget: int, alpha: float = 0.5) -> np.ndarray:
    n = len(features)
    if budget >= n:
        return np.arange(n)

    U, S, Vt = np.linalg.svd(features - features.mean(axis=0), full_matrices=False)
    k = min(5, len(S))
    V_k = Vt[:k].T

    feats_norm = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
    proj = feats_norm @ V_k
    svd_scores = np.sum(proj ** 2, axis=1)

    selected = []
    remaining = set(range(n))
    selected_feats = None

    for _ in range(budget):
        if not remaining:
            break

        if selected_feats is None:
            geom_scores = np.zeros(n)
        else:
            dists = np.linalg.norm(features[list(remaining)] @ selected_feats.T, axis=1)
            geom_scores = dists

        # Normalize
        geom_norm = geom_scores / (geom_scores.max() + 1e-8) if geom_scores.max() > 0 else np.zeros_like(geom_scores)

        # Utility
        utility = alpha * svd_scores[list(remaining)] + (1 - alpha) * geom_norm
        best_idx = list(remaining)[np.argmax(utility)]

        selected.append(best_idx)
        remaining.remove(best_idx)

        if selected_feats is None:
            selected_feats = features[[best_idx]]
        else:
            selected_feats = np.vstack([selected_feats, features[best_idx]])

    return np.array(selected)


def random_selection(n: int, budget: int) -> np.ndarray:
    return np.random.choice(n, size=min(budget, n), replace=False)


def visualize_tsne(
    original: np.ndarray,
    selected_indices: dict,
    title: str,
    output: Path,
):
    all_data = [original]
    all_labels = [np.full(len(original), -1)]

    colors = ['gray', 'red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink']

    for strat_name, indices in selected_indices.items():
        selected_data = original[indices]
        all_data.append(selected_data)
        all_labels.append(np.full(len(selected_data), int(strat_name == 'original') + len(all_labels)))

    X = np.vstack(all_data)
    y = np.concatenate(all_labels)

    # t-SNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_tsne = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(10, 8))

    mask_orig = y == -1
    ax.scatter(X_tsne[mask_orig, 0], X_tsne[mask_orig, 1], c='lightgray', s=10, alpha=0.3, label='Original')

    offset = 0
    for strat_name, indices in selected_indices.items():
        n_selected = len(indices)
        start = offset
        end = offset + n_selected
        ax.scatter(
            X_tsne[start:end, 0],
            X_tsne[start:end, 1],
            c=colors[len(selected_indices) % len(colors)],
            s=50,
            alpha=0.8,
            label=f'{strat_name} ({n_selected})',
            edgecolors='black',
            linewidths=0.5,
        )
        offset += n_selected

    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=150)
    print(f"Saved to {output}")


def analyze_selection(original: np.ndarray, selected: np.ndarray, name: str) -> dict:
    selected_data = original[selected]

    U, S, Vt = np.linalg.svd(original - original.mean(axis=0), full_matrices=False)
    k = 5
    V_k = Vt[:k].T

    original_proj = (original - original.mean(axis=0)) @ V_k
    selected_proj = (selected_data - original.mean(axis=0)) @ V_k

    orig_var = np.sum(original_proj ** 2)
    sel_var = np.sum(selected_proj ** 2)

    from scipy.spatial.distance import pdist
    if len(selected) > 1:
        pairwise = pdist(selected_data)
        mean_dist = np.mean(pairwise)
    else:
        mean_dist = 0

    return {
        'name': name,
        'variance_coverage': sel_var / (orig_var + 1e-8),
        'mean_pairwise_dist': mean_dist,
        'n_selected': len(selected),
    }


def main():
    print("Generating synthetic data...")

    np.random.seed(42)

    n_samples = 500
    dim = 50
    budget = 30

    classes = []
    for i in range(3):
        mean = np.random.randn(dim) * 2
        if i == 0:
            cov_rank = 3
        elif i == 1:
            cov_rank = 10
        else:
            cov_rank = 30
        data = generate_synthetic_class(mean, np.eye(dim), n_samples, rank=cov_rank)
        classes.append(data)

    original = np.vstack(classes)
    labels = np.concatenate([np.full(n_samples, i) for i in range(3)])

    print(f"Original: {len(original)} samples, {dim}D")

    selected_sgfr = []
    selected_random = []

    for i, data in enumerate(classes):
        idx = greedy_sgfr_selection(data, budget, alpha=0.5)
        selected_sgfr.extend([i * n_samples + j for j in idx])

        idx = random_selection(len(data), budget)
        selected_random.extend([i * n_samples + j for j in idx])

    selected_sgfr = np.array(selected_sgfr)
    selected_random = np.array(selected_random)

    output_dir = ROOT / 'reports' / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)

    visualize_tsne(
        original,
        {'SGFR': selected_sgfr, 'Random': selected_random},
        "t-SNE: SGFR vs Random Selection (Synthetic)",
        output_dir / 'demo_tsne_sgfr_vs_random.png',
    )

    print("\n--- Selection Analysis ---")
    for name, indices in [('SGFR', selected_sgfr), ('Random', selected_random)]:
        stats = analyze_selection(original, indices, name)
        print(f"{name}: variance_coverage={stats['variance_coverage']:.3f}, "
              f"mean_dist={stats['mean_pairwise_dist']:.2f}, n={stats['n_selected']}")

    print(f"\nPlot saved to {output_dir / 'demo_tsne_sgfr_vs_random.png'}")


if __name__ == '__main__':
    main()