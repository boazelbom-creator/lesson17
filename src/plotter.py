"""
3D Plotting Module

Creates 3D scatter plots with labels for visualizing dimensionality reduction results.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Optional, Tuple


# Color mapping for categories
COLOR_MAP = {
    'human': 'blue',
    'cat': 'red',
    'dog': 'green',
    'fish': 'orange'
}


def get_first_n_words(sentence: str, n: int = 4) -> str:
    """
    Extract first n words from a sentence.

    Args:
        sentence: Input sentence string
        n: Number of words to extract (default: 4)

    Returns:
        String containing first n words
    """
    words = sentence.split()
    first_n = words[:n]
    return ' '.join(first_n)


def create_3d_plot(
    X_3d: np.ndarray,
    categories: List[str],
    sentences: List[str],
    title: str,
    axis_labels: Tuple[str, str, str],
    explained_variance: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (14, 10),
    marker_size: int = 50,
    label_fontsize: int = 6,
    show_labels: bool = True
) -> plt.Figure:
    """
    Create 3D scatter plot with colored points and text labels.

    Args:
        X_3d: 3D coordinates, shape (n_samples, 3)
        categories: List of category labels for each point
        sentences: List of sentences for labeling
        title: Plot title
        axis_labels: Tuple of (x_label, y_label, z_label)
        explained_variance: Optional explained variance ratios for PCA (default: None)
        figsize: Figure size in inches (default: (14, 10))
        marker_size: Size of scatter plot markers (default: 50)
        label_fontsize: Font size for text labels (default: 6)
        show_labels: Whether to show text labels (default: True)

    Returns:
        Matplotlib figure object
    """
    # Create figure and 3D axes
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    # Extract coordinates
    x = X_3d[:, 0]
    y = X_3d[:, 1]
    z = X_3d[:, 2]

    # Plot each category separately for legend
    unique_categories = ['human', 'cat', 'dog', 'fish']

    for category in unique_categories:
        # Create mask for this category
        mask = np.array(categories) == category

        # Get color
        color = COLOR_MAP[category]

        # Plot scatter points
        ax.scatter(
            x[mask],
            y[mask],
            z[mask],
            c=color,
            label=category.capitalize(),
            s=marker_size,
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )

    # Add text labels (first 4 words of each sentence)
    if show_labels:
        for i, (xi, yi, zi, sent) in enumerate(zip(x, y, z, sentences)):
            label = get_first_n_words(sent, 4)
            ax.text(
                xi, yi, zi,
                label,
                fontsize=label_fontsize,
                alpha=0.8,
                ha='left'
            )

    # Set axis labels
    ax.set_xlabel(axis_labels[0], fontsize=12, fontweight='bold')
    ax.set_ylabel(axis_labels[1], fontsize=12, fontweight='bold')
    ax.set_zlabel(axis_labels[2], fontsize=12, fontweight='bold')

    # Set title
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # Add legend
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)

    # Add grid
    ax.grid(True, alpha=0.3)

    # Add explained variance if provided (PCA only)
    if explained_variance is not None:
        variance_text = "Explained Variance:\n"
        variance_text += f"PC1: {explained_variance[0]*100:.2f}%\n"
        variance_text += f"PC2: {explained_variance[1]*100:.2f}%\n"
        variance_text += f"PC3: {explained_variance[2]*100:.2f}%\n"
        variance_text += f"Total: {sum(explained_variance)*100:.2f}%"

        # Add text box with variance information
        ax.text2D(
            0.02, 0.98,
            variance_text,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7)
        )

    # Adjust layout
    plt.tight_layout()

    return fig


if __name__ == "__main__":
    # Test the plotting module
    print("Testing 3D plotting module...")

    # Generate sample 3D data
    np.random.seed(42)
    n_samples = 120

    # Create 4 clusters in 3D space
    X_3d = np.zeros((n_samples, 3))

    # Human cluster (blue)
    X_3d[0:30] = np.random.randn(30, 3) + [5, 5, 5]

    # Cat cluster (red)
    X_3d[30:60] = np.random.randn(30, 3) + [-5, 5, -5]

    # Dog cluster (green)
    X_3d[60:90] = np.random.randn(30, 3) + [5, -5, -5]

    # Fish cluster (orange)
    X_3d[90:120] = np.random.randn(30, 3) + [-5, -5, 5]

    # Create categories
    categories = ['human'] * 30 + ['cat'] * 30 + ['dog'] * 30 + ['fish'] * 30

    # Create sample sentences
    sentences = [
        f"This is sample sentence number {i} for testing purposes"
        for i in range(120)
    ]

    # Simulate explained variance (for PCA)
    explained_variance = np.array([0.35, 0.25, 0.15])

    try:
        # Test PCA plot
        print("Creating PCA test plot...")
        fig_pca = create_3d_plot(
            X_3d,
            categories,
            sentences,
            title="PCA: 3D Test Plot",
            axis_labels=("PC1", "PC2", "PC3"),
            explained_variance=explained_variance
        )

        # Save
        fig_pca.savefig("/mnt/c/courseAI/lesson17/outputs/test_pca_plot.png",
                        dpi=300, bbox_inches='tight')
        print("✓ Saved test_pca_plot.png")

        # Test t-SNE plot
        print("Creating t-SNE test plot...")
        fig_tsne = create_3d_plot(
            X_3d,
            categories,
            sentences,
            title="t-SNE: 3D Test Plot",
            axis_labels=("t-SNE 1", "t-SNE 2", "t-SNE 3"),
            explained_variance=None
        )

        # Save
        fig_tsne.savefig("/mnt/c/courseAI/lesson17/outputs/test_tsne_plot.png",
                         dpi=300, bbox_inches='tight')
        print("✓ Saved test_tsne_plot.png")

        print("\n✓ Plotting module test completed successfully!")

        # Close figures to free memory
        plt.close('all')

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
