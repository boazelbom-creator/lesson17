"""
t-SNE Visualization Module

Applies t-SNE dimensionality reduction using scikit-learn.
"""

import numpy as np
from sklearn.manifold import TSNE


def apply_tsne(
    X: np.ndarray,
    n_components: int = 3,
    perplexity: float = 30.0,
    max_iter: int = 1000,
    random_state: int = 42,
    learning_rate: str = 'auto',
    metric: str = 'euclidean',
    verbose: int = 1
) -> np.ndarray:
    """
    Apply t-SNE dimensionality reduction.

    t-SNE (t-Distributed Stochastic Neighbor Embedding) is a non-linear
    dimensionality reduction technique that is particularly good at
    preserving local structure and creating visualizations.

    Args:
        X: Input data matrix, shape (n_samples, n_features)
        n_components: Target number of dimensions (default: 3)
        perplexity: Balance between local and global structure (default: 30.0)
                   Typical range: 5-50
        max_iter: Maximum number of iterations (default: 1000)
        random_state: Random seed for reproducibility (default: 42)
        learning_rate: Learning rate for optimization (default: 'auto')
        metric: Distance metric to use (default: 'euclidean')
        verbose: Verbosity level (default: 1, shows progress)

    Returns:
        Transformed data, shape (n_samples, n_components)
    """
    print(f"  Configuring t-SNE...")
    print(f"    n_components: {n_components}")
    print(f"    perplexity: {perplexity}")
    print(f"    max_iter: {max_iter}")
    print(f"    random_state: {random_state}")

    # Create t-SNE object
    tsne = TSNE(
        n_components=n_components,
        perplexity=perplexity,
        max_iter=max_iter,
        random_state=random_state,
        learning_rate=learning_rate,
        metric=metric,
        verbose=verbose
    )

    # Fit and transform
    print(f"  Running t-SNE (this may take a minute)...")
    X_transformed = tsne.fit_transform(X)

    # Validation
    assert X_transformed.shape == (X.shape[0], n_components), \
        f"Expected shape ({X.shape[0]}, {n_components}), got {X_transformed.shape}"

    assert not np.any(np.isnan(X_transformed)), \
        "NaN values detected in t-SNE output"

    assert np.all(np.isfinite(X_transformed)), \
        "Infinite values detected in t-SNE output"

    print(f"  t-SNE completed: {X_transformed.shape}")

    return X_transformed


if __name__ == "__main__":
    # Test t-SNE
    print("Testing t-SNE implementation...")

    # Generate sample data
    np.random.seed(42)
    n_samples = 100
    n_features = 50

    X = np.random.randn(n_samples, n_features)

    # Add some structure
    X[:30, :10] += 5  # Cluster 1
    X[30:60, 10:20] += 5  # Cluster 2
    X[60:, 20:30] += 5  # Cluster 3

    print(f"Generated sample data: {X.shape}")

    try:
        # Apply t-SNE
        X_tsne = apply_tsne(X, n_components=3, max_iter=500, verbose=1)

        print("\n✓ t-SNE completed successfully!")
        print(f"  Transformed shape: {X_tsne.shape}")
        print(f"  Value range:")
        print(f"    Min: {X_tsne.min():.2f}")
        print(f"    Max: {X_tsne.max():.2f}")
        print(f"    Mean: {X_tsne.mean():.2f}")
        print(f"    Std: {X_tsne.std():.2f}")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
