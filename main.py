#!/usr/bin/env python3
"""
Main Execution Script for 3D Behavioral Text Visualization

This script orchestrates the complete pipeline:
1. Load sentences from lesson16
2. Vectorize using Word2Vec
3. Apply PCA (manual NumPy implementation)
4. Apply t-SNE
5. Create 3D visualizations
6. Save all outputs
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time

from src.data_loader import load_sentences
from src.vectorizer import vectorize_all_sentences
from src.pca_manual import compute_pca
from src.tsne_visualizer import apply_tsne
from src.plotter import create_3d_plot


def print_banner(text: str):
    """Print a formatted banner."""
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def print_step(step_num: int, total_steps: int, description: str):
    """Print a step header."""
    print(f"\n[{step_num}/{total_steps}] {description}")


def main():
    """Main execution function."""
    # Start timer
    start_time = time.time()

    print_banner("3D Behavioral Text Visualization using PCA and t-SNE")

    # Configuration
    DATA_PATH = "../lesson16/data/training_sentences.json"
    OUTPUT_DIR = Path("outputs")
    VECTOR_SIZE = 100
    WORD2VEC_EPOCHS = 100
    N_COMPONENTS = 3
    TSNE_PERPLEXITY = 30
    TSNE_ITERATIONS = 1000
    RANDOM_SEED = 42

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ========================================================================
    # STEP 1: Load Data
    # ========================================================================
    print_step(1, 6, "Loading sentences from lesson16...")
    try:
        sentences, categories = load_sentences(DATA_PATH)
        print(f"✓ Loaded {len(sentences)} sentences")
        print(f"  Categories: {set(categories)}")

        # Show sample
        print(f"\n  Sample sentence:")
        print(f"    '{sentences[0][:80]}...'")
        print(f"    Category: {categories[0]}")

    except FileNotFoundError:
        print(f"✗ Error: Data file not found at {DATA_PATH}")
        print(f"  Please ensure lesson16 data exists at the correct path.")
        return
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return

    # ========================================================================
    # STEP 2: Vectorization
    # ========================================================================
    print_step(2, 6, "Vectorizing sentences using Word2Vec...")
    vec_start = time.time()

    try:
        X = vectorize_all_sentences(
            sentences,
            vector_size=VECTOR_SIZE,
            epochs=WORD2VEC_EPOCHS,
            seed=RANDOM_SEED
        )
        vec_time = time.time() - vec_start

        print(f"✓ Generated vectors of shape {X.shape}")
        print(f"  Time: {vec_time:.2f} seconds")
        print(f"  Mean: {X.mean():.4f}, Std: {X.std():.4f}")

    except Exception as e:
        print(f"✗ Error during vectorization: {e}")
        import traceback
        traceback.print_exc()
        return

    # ========================================================================
    # STEP 3: PCA (Manual Implementation)
    # ========================================================================
    print_step(3, 6, "Applying manual PCA (NumPy only)...")
    pca_start = time.time()

    try:
        pca_results = compute_pca(X, n_components=N_COMPONENTS)
        pca_time = time.time() - pca_start

        X_3d_pca = pca_results['transformed']
        explained_var = pca_results['explained_variance_ratio']

        print(f"✓ Reduced to 3D: {X_3d_pca.shape}")
        print(f"  Time: {pca_time:.2f} seconds")
        print(f"\n  Explained Variance:")
        for i, var in enumerate(explained_var):
            print(f"    PC{i+1}: {var*100:.2f}%")
        print(f"    Total: {sum(explained_var)*100:.2f}%")

        # Save PCA vectors
        np.save(OUTPUT_DIR / "pca_vectors.npy", X_3d_pca)
        print(f"\n  Saved PCA vectors to {OUTPUT_DIR}/pca_vectors.npy")

    except Exception as e:
        print(f"✗ Error during PCA: {e}")
        import traceback
        traceback.print_exc()
        return

    # ========================================================================
    # STEP 4: t-SNE
    # ========================================================================
    print_step(4, 6, "Applying t-SNE...")
    tsne_start = time.time()

    try:
        # Use standardized data from PCA results
        X_3d_tsne = apply_tsne(
            pca_results['standardized'],
            n_components=N_COMPONENTS,
            perplexity=TSNE_PERPLEXITY,
            max_iter=TSNE_ITERATIONS,
            random_state=RANDOM_SEED,
            verbose=1
        )
        tsne_time = time.time() - tsne_start

        print(f"✓ t-SNE completed: {X_3d_tsne.shape}")
        print(f"  Time: {tsne_time:.2f} seconds")

        # Save t-SNE vectors
        np.save(OUTPUT_DIR / "tsne_vectors.npy", X_3d_tsne)
        print(f"  Saved t-SNE vectors to {OUTPUT_DIR}/tsne_vectors.npy")

    except Exception as e:
        print(f"✗ Error during t-SNE: {e}")
        import traceback
        traceback.print_exc()
        return

    # ========================================================================
    # STEP 5: Create PCA Visualization
    # ========================================================================
    print_step(5, 6, "Creating PCA visualization...")
    plot_start = time.time()

    try:
        fig_pca = create_3d_plot(
            X_3d_pca,
            categories,
            sentences,
            title="PCA: 3D Projection of Behavioral Sentences",
            axis_labels=("PC1", "PC2", "PC3"),
            explained_variance=explained_var
        )

        # Save plot
        pca_plot_path = OUTPUT_DIR / "pca_3d_plot.png"
        fig_pca.savefig(pca_plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {pca_plot_path}")

        # Close figure to free memory
        plt.close(fig_pca)

    except Exception as e:
        print(f"✗ Error creating PCA plot: {e}")
        import traceback
        traceback.print_exc()

    # ========================================================================
    # STEP 6: Create t-SNE Visualization
    # ========================================================================
    print_step(6, 6, "Creating t-SNE visualization...")

    try:
        fig_tsne = create_3d_plot(
            X_3d_tsne,
            categories,
            sentences,
            title="t-SNE: 3D Projection of Behavioral Sentences",
            axis_labels=("t-SNE 1", "t-SNE 2", "t-SNE 3"),
            explained_variance=None  # t-SNE doesn't have explained variance
        )

        # Save plot
        tsne_plot_path = OUTPUT_DIR / "tsne_3d_plot.png"
        fig_tsne.savefig(tsne_plot_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {tsne_plot_path}")

        plot_time = time.time() - plot_start
        print(f"  Plotting time: {plot_time:.2f} seconds")

        # Close figure to free memory
        plt.close(fig_tsne)

    except Exception as e:
        print(f"✗ Error creating t-SNE plot: {e}")
        import traceback
        traceback.print_exc()

    # ========================================================================
    # Summary
    # ========================================================================
    total_time = time.time() - start_time

    print_banner("Pipeline Completed Successfully!")

    print(f"\nTiming Summary:")
    print(f"  Vectorization: {vec_time:.2f}s")
    print(f"  PCA:           {pca_time:.2f}s")
    print(f"  t-SNE:         {tsne_time:.2f}s")
    print(f"  Plotting:      {plot_time:.2f}s")
    print(f"  Total:         {total_time:.2f}s")

    print(f"\nOutput Files:")
    print(f"  ✓ {OUTPUT_DIR}/pca_3d_plot.png")
    print(f"  ✓ {OUTPUT_DIR}/tsne_3d_plot.png")
    print(f"  ✓ {OUTPUT_DIR}/pca_vectors.npy")
    print(f"  ✓ {OUTPUT_DIR}/tsne_vectors.npy")

    print(f"\nNext Steps:")
    print(f"  • Open the PNG files to view visualizations")
    print(f"  • Examine how PCA and t-SNE compare")
    print(f"  • Look for category clustering patterns")
    print(f"  • Zoom in on plots to read individual labels")

    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
