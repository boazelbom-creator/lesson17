"""
Manual PCA Implementation Module

Implements Principal Component Analysis from scratch using only NumPy.
No sklearn allowed in this module.
"""

import numpy as np
from typing import Dict, Tuple


def standardize(X: np.ndarray) -> np.ndarray:
    """
    Standardize features to have mean=0 and std=1 (z-score normalization).

    Formula: z = (x - μ) / σ

    Args:
        X: Input data matrix, shape (n_samples, n_features)

    Returns:
        Standardized data matrix, shape (n_samples, n_features)
    """
    # Calculate mean and std for each feature (column)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)

    # Avoid division by zero
    std = np.where(std == 0, 1, std)

    # Standardize
    X_standardized = (X - mean) / std

    # Validation: verify mean ≈ 0 and std ≈ 1
    result_mean = np.mean(X_standardized, axis=0)
    result_std = np.std(X_standardized, axis=0)

    # Use max absolute value for better numerical stability check
    max_mean_deviation = np.max(np.abs(result_mean))
    max_std_deviation = np.max(np.abs(result_std - 1))

    assert max_mean_deviation < 1e-5, \
        f"Standardization failed: mean not close to 0. Max deviation: {max_mean_deviation}"

    assert max_std_deviation < 1e-5, \
        f"Standardization failed: std not close to 1. Max deviation: {max_std_deviation}"

    return X_standardized


def center_data(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Center data by subtracting the mean of each feature.

    Formula: X_centered = X - mean(X, axis=0)

    Args:
        X: Input data matrix, shape (n_samples, n_features)

    Returns:
        Tuple of (centered_data, means)
    """
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    return X_centered, mean


def compute_covariance_matrix(X_centered: np.ndarray) -> np.ndarray:
    """
    Compute covariance matrix.

    Formula: Cov = (X^T @ X) / (n - 1)

    Args:
        X_centered: Centered data matrix, shape (n_samples, n_features)

    Returns:
        Covariance matrix, shape (n_features, n_features)
    """
    n_samples = X_centered.shape[0]

    # Compute covariance matrix
    cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

    # Validation: covariance matrix should be symmetric
    assert np.allclose(cov_matrix, cov_matrix.T), \
        "Covariance matrix is not symmetric"

    return cov_matrix


def compute_eigendecomposition(cov_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute eigenvalues and eigenvectors of covariance matrix.

    Args:
        cov_matrix: Covariance matrix, shape (n_features, n_features)

    Returns:
        Tuple of (eigenvalues, eigenvectors)
        - eigenvalues: array of shape (n_features,), sorted descending
        - eigenvectors: matrix of shape (n_features, n_features), columns are eigenvectors
    """
    # Use eigh for symmetric matrices (more stable than eig)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # eigh returns eigenvalues in ascending order, we need descending
    # Reverse the order
    eigenvalues = eigenvalues[::-1]
    eigenvectors = eigenvectors[:, ::-1]

    # Validation: eigenvalues should be non-negative for covariance matrix
    if np.any(eigenvalues < -1e-10):
        print(f"Warning: Negative eigenvalues detected (min: {eigenvalues.min()})")
        print("This may be due to numerical errors. Clipping to zero.")
        eigenvalues = np.maximum(eigenvalues, 0)

    # Validation: eigenvectors should be orthonormal
    # V^T @ V should be identity matrix
    V_T_V = eigenvectors.T @ eigenvectors
    identity = np.eye(len(eigenvalues))

    if not np.allclose(V_T_V, identity, atol=1e-6):
        print("Warning: Eigenvectors are not perfectly orthonormal")
        print(f"Max deviation: {np.abs(V_T_V - identity).max()}")

    return eigenvalues, eigenvectors


def select_components(
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
    n_components: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select top k principal components.

    Args:
        eigenvalues: Array of eigenvalues, sorted descending
        eigenvectors: Matrix of eigenvectors
        n_components: Number of components to select

    Returns:
        Tuple of (selected_eigenvalues, selected_eigenvectors)
    """
    # Select top n_components
    selected_eigenvalues = eigenvalues[:n_components]
    selected_eigenvectors = eigenvectors[:, :n_components]

    return selected_eigenvalues, selected_eigenvectors


def project_data(X_centered: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    """
    Project data onto principal components.

    Formula: X_projected = X_centered @ eigenvectors

    Args:
        X_centered: Centered data, shape (n_samples, n_features)
        eigenvectors: Principal components, shape (n_features, n_components)

    Returns:
        Projected data, shape (n_samples, n_components)
    """
    X_projected = X_centered @ eigenvectors
    return X_projected


def compute_explained_variance_ratio(
    eigenvalues: np.ndarray,
    n_components: int
) -> np.ndarray:
    """
    Compute explained variance ratio for selected components.

    Formula: explained_variance_ratio[i] = eigenvalue[i] / sum(all_eigenvalues)

    Args:
        eigenvalues: Array of all eigenvalues, sorted descending
        n_components: Number of components to compute ratio for

    Returns:
        Array of explained variance ratios, shape (n_components,)
    """
    total_variance = np.sum(eigenvalues)

    # Avoid division by zero
    if total_variance == 0:
        return np.zeros(n_components)

    explained_variance = eigenvalues[:n_components] / total_variance

    return explained_variance


def compute_pca(X: np.ndarray, n_components: int = 3) -> Dict:
    """
    Complete PCA pipeline: standardize, center, compute covariance,
    eigendecomposition, select components, project.

    This is the master function that orchestrates the entire PCA process.

    Args:
        X: Input data matrix, shape (n_samples, n_features)
        n_components: Number of principal components to compute (default: 3)

    Returns:
        Dictionary with keys:
            - 'transformed': Projected data in 3D, shape (n_samples, n_components)
            - 'eigenvalues': All eigenvalues, sorted descending
            - 'eigenvectors': All eigenvectors
            - 'explained_variance_ratio': Variance ratios for selected components
            - 'standardized': Standardized input data
            - 'centered': Centered standardized data
            - 'selected_eigenvectors': Top n_components eigenvectors
    """
    print("  Running manual PCA implementation...")

    # Step 1: Standardize (z-score normalization)
    print("    Step 1/6: Standardizing features...")
    X_standardized = standardize(X)

    # Step 2: Center data (subtract mean)
    print("    Step 2/6: Centering data...")
    X_centered, means = center_data(X_standardized)

    # Step 3: Compute covariance matrix
    print("    Step 3/6: Computing covariance matrix...")
    cov_matrix = compute_covariance_matrix(X_centered)
    print(f"              Covariance matrix shape: {cov_matrix.shape}")

    # Step 4: Eigendecomposition
    print("    Step 4/6: Computing eigenvalues and eigenvectors...")
    eigenvalues, eigenvectors = compute_eigendecomposition(cov_matrix)
    print(f"              Found {len(eigenvalues)} eigenvalues")

    # Step 5: Select top n_components
    print(f"    Step 5/6: Selecting top {n_components} components...")
    selected_eigenvalues, selected_eigenvectors = select_components(
        eigenvalues, eigenvectors, n_components
    )

    # Step 6: Project data onto principal components
    print("    Step 6/6: Projecting data to 3D...")
    X_transformed = project_data(X_centered, selected_eigenvectors)
    print(f"              Transformed data shape: {X_transformed.shape}")

    # Compute explained variance ratio
    explained_variance = compute_explained_variance_ratio(eigenvalues, n_components)

    # Validation: check output shape
    assert X_transformed.shape == (X.shape[0], n_components), \
        f"Expected shape ({X.shape[0]}, {n_components}), got {X_transformed.shape}"

    # Return all results
    return {
        'transformed': X_transformed,
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'selected_eigenvectors': selected_eigenvectors,
        'explained_variance_ratio': explained_variance,
        'standardized': X_standardized,
        'centered': X_centered
    }


if __name__ == "__main__":
    # Test the manual PCA implementation
    print("Testing manual PCA implementation...")

    # Generate sample data
    np.random.seed(42)
    n_samples = 100
    n_features = 50

    # Create data with some structure
    X = np.random.randn(n_samples, n_features)

    # Add some correlation
    X[:, 1] = X[:, 0] + np.random.randn(n_samples) * 0.5
    X[:, 2] = -X[:, 0] + np.random.randn(n_samples) * 0.5

    print(f"Generated sample data: {X.shape}")

    try:
        # Run PCA
        results = compute_pca(X, n_components=3)

        print("\n✓ PCA completed successfully!")
        print(f"  Transformed shape: {results['transformed'].shape}")
        print(f"  Explained variance:")
        for i, var in enumerate(results['explained_variance_ratio']):
            print(f"    PC{i+1}: {var*100:.2f}%")
        print(f"    Total: {sum(results['explained_variance_ratio'])*100:.2f}%")

        # Compare with sklearn
        print("\nComparing with sklearn PCA...")
        from sklearn.decomposition import PCA

        pca_sklearn = PCA(n_components=3)
        X_sklearn = pca_sklearn.fit_transform(X)

        # Check correlation (may differ in sign)
        for i in range(3):
            corr = np.abs(np.corrcoef(
                results['transformed'][:, i],
                X_sklearn[:, i]
            )[0, 1])
            print(f"  PC{i+1} correlation with sklearn: {corr:.6f}")

        # Check explained variance
        var_diff = np.abs(
            results['explained_variance_ratio'] -
            pca_sklearn.explained_variance_ratio_
        )
        print(f"  Explained variance difference: {var_diff.max():.6f}")

        if np.all(var_diff < 0.01):
            print("\n✓ Manual PCA matches sklearn implementation!")
        else:
            print("\n⚠ Warning: Some differences detected")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
