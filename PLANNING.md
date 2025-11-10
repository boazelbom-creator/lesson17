# Implementation Planning
## 3D Behavioral Text Visualization using PCA and t-SNE

---

## Overview

This document outlines the step-by-step implementation plan for creating 3D visualizations of behavioral text data using manual PCA and t-SNE dimensionality reduction techniques.

---

## Phase 1: Environment Setup ✓

**Objective**: Prepare development environment and project structure

**Tasks**:
- [x] Create project directory structure (`src/`, `outputs/`, `data/`)
- [x] Create virtual environment
- [x] Install dependencies (numpy, gensim, matplotlib, scikit-learn, scipy)
- [x] Create `requirements.txt`
- [ ] Create all markdown documentation files

**Expected Output**:
- Functional virtual environment with all libraries installed
- Clean project structure ready for development

---

## Phase 2: Data Loading

**Objective**: Load and validate the 120 behavioral sentences from lesson16

**Implementation Details**:

### Module: `src/data_loader.py`

**Functions to implement**:
```python
def load_sentences(file_path: str) -> tuple[list[str], list[str]]:
    """
    Load sentences from JSON file.

    Args:
        file_path: Path to training_sentences.json

    Returns:
        tuple of (sentences, categories)
    """
```

**Tasks**:
- [ ] Implement JSON file reading
- [ ] Extract `text` field from each sentence object
- [ ] Extract `category` field for color mapping
- [ ] Validate that 120 sentences are loaded
- [ ] Verify 4 categories: human, cat, dog, fish (30 each)

**Expected Output**:
- List of 120 sentence strings
- List of 120 category labels
- Validation confirmation

---

## Phase 3: Text Vectorization

**Objective**: Convert sentences to numerical vectors using Word2Vec

**Implementation Details**:

### Module: `src/vectorizer.py`

**Functions to implement**:

```python
def tokenize_sentences(sentences: list[str]) -> list[list[str]]:
    """Tokenize sentences into words."""

def train_word2vec(tokenized_sentences: list[list[str]]) -> Word2VecModel:
    """Train Word2Vec model on corpus."""

def sentence_to_vector(sentence: list[str], model: Word2VecModel) -> np.ndarray:
    """Convert tokenized sentence to vector by averaging word embeddings."""

def vectorize_all_sentences(sentences: list[str]) -> np.ndarray:
    """Complete vectorization pipeline."""
```

**Word2Vec Configuration**:
- `vector_size=100` (embedding dimension)
- `window=5` (context window)
- `min_count=1` (include all words)
- `workers=4` (parallel processing)
- `sg=0` (use CBOW, faster than skip-gram)
- `epochs=100` (sufficient training)
- `seed=42` (reproducibility)

**Sentence Vector Aggregation Strategy**:
- Average all word vectors in a sentence
- Handle out-of-vocabulary words (skip them)
- Ensure all sentence vectors have same dimensionality

**Tasks**:
- [ ] Implement tokenization (simple split or use nltk)
- [ ] Train Word2Vec model
- [ ] Implement sentence vectorization
- [ ] Generate vectors for all 120 sentences
- [ ] Validate output shape: (120, embedding_dim)

**Expected Output**:
- Matrix of shape (120, 100) containing sentence vectors
- Word2Vec model saved for reference

---

## Phase 4: PCA Implementation (Manual - NumPy Only)

**Objective**: Implement PCA from scratch to reduce vectors to 3D

**Implementation Details**:

### Module: `src/pca_manual.py`

**Functions to implement**:

```python
def standardize(X: np.ndarray) -> np.ndarray:
    """Standardize features to mean=0, std=1."""

def center_data(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Center data by subtracting mean. Returns centered data and means."""

def compute_covariance_matrix(X_centered: np.ndarray) -> np.ndarray:
    """Compute covariance matrix."""

def compute_pca(X: np.ndarray, n_components: int = 3) -> dict:
    """
    Complete PCA pipeline.

    Returns:
        dict with keys: 'transformed', 'eigenvalues', 'eigenvectors',
                       'explained_variance_ratio'
    """
```

**Step-by-Step Algorithm**:

### Step 1: Standardization
```python
# Formula: z = (x - μ) / σ
mean = np.mean(X, axis=0)
std = np.std(X, axis=0)
X_standardized = (X - mean) / std

# Validation
assert np.allclose(np.mean(X_standardized, axis=0), 0, atol=1e-10)
assert np.allclose(np.std(X_standardized, axis=0), 1, atol=1e-10)
```

### Step 2: Mean Centering
```python
# Subtract mean from each feature
mean = np.mean(X_standardized, axis=0)
X_centered = X_standardized - mean
```

### Step 3: Covariance Matrix
```python
# Formula: Cov = (X^T @ X) / (n - 1)
n_samples = X_centered.shape[0]
cov_matrix = (X_centered.T @ X_centered) / (n_samples - 1)

# Validation: should be symmetric
assert np.allclose(cov_matrix, cov_matrix.T)
```

### Step 4: Eigendecomposition
```python
# For symmetric matrices, use eigh (more stable)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Note: eigh returns sorted in ascending order, need to reverse
eigenvalues = eigenvalues[::-1]
eigenvectors = eigenvectors[:, ::-1]
```

### Step 5: Select Top 3 Components
```python
top_k = 3
principal_components = eigenvectors[:, :top_k]  # Shape: (embedding_dim, 3)
```

### Step 6: Project Data
```python
X_3d = X_centered @ principal_components  # Shape: (120, 3)
```

### Step 7: Explained Variance Ratio
```python
total_variance = np.sum(eigenvalues)
explained_variance = eigenvalues[:top_k] / total_variance
cumulative_variance = np.sum(explained_variance)

print(f"PC1: {explained_variance[0]*100:.2f}%")
print(f"PC2: {explained_variance[1]*100:.2f}%")
print(f"PC3: {explained_variance[2]*100:.2f}%")
print(f"Total: {cumulative_variance*100:.2f}%")
```

**Tasks**:
- [ ] Implement standardization with validation
- [ ] Implement mean centering
- [ ] Implement covariance matrix computation
- [ ] Implement eigendecomposition
- [ ] Select top 3 eigenvectors
- [ ] Project data to 3D
- [ ] Calculate explained variance ratio
- [ ] Compare with sklearn PCA for verification

**Expected Output**:
- 3D coordinates for 120 sentences: shape (120, 3)
- Explained variance ratios for PC1, PC2, PC3
- Validation that manual implementation matches sklearn

---

## Phase 5: t-SNE Implementation

**Objective**: Apply t-SNE for comparison with PCA

**Implementation Details**:

### Module: `src/tsne_visualizer.py`

**Functions to implement**:

```python
def apply_tsne(X: np.ndarray, n_components: int = 3) -> np.ndarray:
    """
    Apply t-SNE dimensionality reduction.

    Args:
        X: Input vectors (standardized)
        n_components: Target dimensions (3)

    Returns:
        Transformed 3D coordinates
    """
```

**t-SNE Configuration**:
```python
from sklearn.manifold import TSNE

tsne = TSNE(
    n_components=3,
    perplexity=30,
    n_iter=1000,
    random_state=42,
    learning_rate='auto',
    metric='euclidean',
    verbose=1  # Show progress
)

X_3d_tsne = tsne.fit_transform(X_standardized)
```

**Tasks**:
- [ ] Import and configure TSNE
- [ ] Apply transformation to standardized vectors
- [ ] Validate output shape: (120, 3)
- [ ] Save transformed coordinates

**Expected Output**:
- 3D coordinates from t-SNE: shape (120, 3)
- Console output showing iteration progress

---

## Phase 6: 3D Visualization

**Objective**: Create publication-quality 3D scatter plots with labels

**Implementation Details**:

### Module: `src/plotter.py`

**Functions to implement**:

```python
def create_3d_plot(
    X_3d: np.ndarray,
    categories: list[str],
    sentences: list[str],
    title: str,
    axis_labels: tuple[str, str, str],
    explained_variance: list[float] = None
) -> matplotlib.figure.Figure:
    """Create 3D scatter plot with labels."""
```

**Color Mapping**:
```python
color_map = {
    'human': 'blue',
    'cat': 'red',
    'dog': 'green',
    'fish': 'orange'
}
```

**Label Generation**:
```python
def get_first_n_words(sentence: str, n: int = 4) -> str:
    """Extract first n words from sentence."""
    words = sentence.split()
    return ' '.join(words[:n])
```

**Plotting Code Structure**:
```python
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(14, 10))
ax = fig.add_subplot(111, projection='3d')

# Plot points by category
for category in ['human', 'cat', 'dog', 'fish']:
    mask = np.array(categories) == category
    ax.scatter(
        X_3d[mask, 0],
        X_3d[mask, 1],
        X_3d[mask, 2],
        c=color_map[category],
        label=category,
        s=50,  # marker size
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )

# Add text labels (first 4 words)
for i, (x, y, z, sent) in enumerate(zip(X_3d[:, 0], X_3d[:, 1], X_3d[:, 2], sentences)):
    label = get_first_n_words(sent, 4)
    ax.text(x, y, z, label, fontsize=6, alpha=0.8)

# Formatting
ax.set_xlabel(axis_labels[0], fontsize=12, fontweight='bold')
ax.set_ylabel(axis_labels[1], fontsize=12, fontweight='bold')
ax.set_zlabel(axis_labels[2], fontsize=12, fontweight='bold')
ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)

# Add explained variance if provided (PCA only)
if explained_variance:
    variance_text = f"Explained Variance:\n"
    variance_text += f"PC1: {explained_variance[0]*100:.2f}%\n"
    variance_text += f"PC2: {explained_variance[1]*100:.2f}%\n"
    variance_text += f"PC3: {explained_variance[2]*100:.2f}%\n"
    variance_text += f"Total: {sum(explained_variance)*100:.2f}%"

    ax.text2D(0.02, 0.98, variance_text,
              transform=ax.transAxes,
              fontsize=9,
              verticalalignment='top',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
return fig
```

**Tasks**:
- [ ] Implement color mapping function
- [ ] Implement first-4-words extraction
- [ ] Create 3D scatter plot function
- [ ] Add text labels to all points
- [ ] Add legend and axis labels
- [ ] Add explained variance annotation (PCA only)
- [ ] Save plots as PNG files (high DPI)

**Expected Output**:
- PCA 3D plot: `outputs/pca_3d_plot.png`
- t-SNE 3D plot: `outputs/tsne_3d_plot.png`
- Both plots with 120 colored points and text labels

---

## Phase 7: Main Execution Script

**Objective**: Orchestrate the complete pipeline

**Implementation Details**:

### File: `main.py`

```python
#!/usr/bin/env python3
"""
Main execution script for 3D Behavioral Text Visualization.
"""

import numpy as np
from pathlib import Path

from src.data_loader import load_sentences
from src.vectorizer import vectorize_all_sentences
from src.pca_manual import compute_pca
from src.tsne_visualizer import apply_tsne
from src.plotter import create_3d_plot

def main():
    print("=" * 70)
    print("3D Behavioral Text Visualization using PCA and t-SNE")
    print("=" * 70)

    # Phase 1: Load data
    print("\n[1/6] Loading sentences from lesson16...")
    sentences, categories = load_sentences("../lesson16/data/training_sentences.json")
    print(f"✓ Loaded {len(sentences)} sentences")
    print(f"  Categories: {set(categories)}")

    # Phase 2: Vectorization
    print("\n[2/6] Vectorizing sentences using Word2Vec...")
    X = vectorize_all_sentences(sentences)
    print(f"✓ Generated vectors of shape {X.shape}")

    # Phase 3: PCA
    print("\n[3/6] Applying manual PCA (NumPy only)...")
    pca_results = compute_pca(X, n_components=3)
    X_3d_pca = pca_results['transformed']
    explained_var = pca_results['explained_variance_ratio']
    print(f"✓ Reduced to 3D: {X_3d_pca.shape}")
    print(f"  Explained Variance:")
    print(f"    PC1: {explained_var[0]*100:.2f}%")
    print(f"    PC2: {explained_var[1]*100:.2f}%")
    print(f"    PC3: {explained_var[2]*100:.2f}%")
    print(f"    Total: {sum(explained_var)*100:.2f}%")

    # Phase 4: t-SNE
    print("\n[4/6] Applying t-SNE...")
    X_3d_tsne = apply_tsne(pca_results['standardized'], n_components=3)
    print(f"✓ t-SNE completed: {X_3d_tsne.shape}")

    # Phase 5: Visualize PCA
    print("\n[5/6] Creating PCA visualization...")
    fig_pca = create_3d_plot(
        X_3d_pca,
        categories,
        sentences,
        title="PCA: 3D Projection of Behavioral Sentences",
        axis_labels=("PC1", "PC2", "PC3"),
        explained_variance=explained_var
    )
    fig_pca.savefig("outputs/pca_3d_plot.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: outputs/pca_3d_plot.png")

    # Phase 6: Visualize t-SNE
    print("\n[6/6] Creating t-SNE visualization...")
    fig_tsne = create_3d_plot(
        X_3d_tsne,
        categories,
        sentences,
        title="t-SNE: 3D Projection of Behavioral Sentences",
        axis_labels=("t-SNE 1", "t-SNE 2", "t-SNE 3"),
        explained_variance=None
    )
    fig_tsne.savefig("outputs/tsne_3d_plot.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: outputs/tsne_3d_plot.png")

    # Save numerical results
    np.save("outputs/pca_vectors.npy", X_3d_pca)
    np.save("outputs/tsne_vectors.npy", X_3d_tsne)
    print("\n✓ Saved 3D coordinates to outputs/")

    print("\n" + "=" * 70)
    print("Pipeline completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()
```

**Tasks**:
- [ ] Create main.py with pipeline orchestration
- [ ] Add progress indicators
- [ ] Add error handling
- [ ] Save all outputs

**Expected Output**:
- Console output showing progress
- All visualization files saved
- 3D coordinate arrays saved

---

## Phase 8: Testing and Validation

**Objective**: Verify correctness of implementation

**Validation Tests**:

### Test 1: PCA Validation
```python
# Compare manual PCA with sklearn
from sklearn.decomposition import PCA

pca_sklearn = PCA(n_components=3)
X_sklearn = pca_sklearn.fit_transform(X_standardized)

# Check if results are similar (may differ in sign)
for i in range(3):
    correlation = np.abs(np.corrcoef(X_3d_pca[:, i], X_sklearn[:, i])[0, 1])
    assert correlation > 0.99, f"PC{i+1} mismatch"

# Check explained variance
sklearn_var = pca_sklearn.explained_variance_ratio_
assert np.allclose(explained_var, sklearn_var, atol=0.01)
```

### Test 2: Data Integrity
```python
# Verify all points are plotted
assert X_3d_pca.shape[0] == 120
assert X_3d_tsne.shape[0] == 120

# Verify no NaN values
assert not np.any(np.isnan(X_3d_pca))
assert not np.any(np.isnan(X_3d_tsne))

# Verify 4 categories
assert len(set(categories)) == 4
assert set(categories) == {'human', 'cat', 'dog', 'fish'}
```

### Test 3: Visualization Quality
- [ ] Manual inspection: all 120 points visible
- [ ] Manual inspection: 4 distinct colors
- [ ] Manual inspection: labels readable (first 4 words)
- [ ] Manual inspection: no excessive label overlap

**Tasks**:
- [ ] Write validation script
- [ ] Run all tests
- [ ] Document any issues found
- [ ] Fix bugs and re-test

---

## Phase 9: Documentation Finalization

**Objective**: Complete all documentation

**Tasks**:
- [ ] Finalize README.md with usage instructions
- [ ] Complete CLAUDE.md with development notes
- [ ] Update TASKS.md checklist
- [ ] Add code comments and docstrings
- [ ] Create examples in documentation

---

## Development Best Practices

### Code Style
- Use type hints for all function signatures
- Write Google-style docstrings
- Keep functions focused and modular
- Use meaningful variable names

### Error Handling
```python
# Example
if not Path(file_path).exists():
    raise FileNotFoundError(f"Data file not found: {file_path}")

if X.shape[0] != 120:
    raise ValueError(f"Expected 120 sentences, got {X.shape[0]}")
```

### Reproducibility
```python
# Set all random seeds
import random
import numpy as np

random.seed(42)
np.random.seed(42)
```

### Performance Monitoring
```python
import time

start = time.time()
# ... operation ...
elapsed = time.time() - start
print(f"Completed in {elapsed:.2f} seconds")
```

---

## Timeline Estimate

- **Phase 1**: 15 minutes (environment setup) ✓
- **Phase 2**: 15 minutes (data loading)
- **Phase 3**: 30 minutes (vectorization)
- **Phase 4**: 45 minutes (PCA implementation)
- **Phase 5**: 15 minutes (t-SNE)
- **Phase 6**: 30 minutes (visualization)
- **Phase 7**: 15 minutes (main script)
- **Phase 8**: 30 minutes (testing)
- **Phase 9**: 30 minutes (documentation)

**Total Estimated Time**: ~3.5 hours

---

## Success Criteria

- [x] Virtual environment created and dependencies installed
- [ ] All 120 sentences loaded successfully
- [ ] Word2Vec model trained and sentence vectors generated
- [ ] Manual PCA implemented using only NumPy
- [ ] PCA validates against sklearn implementation
- [ ] Explained variance ratio calculated and displayed
- [ ] t-SNE applied successfully
- [ ] Both 3D plots generated with correct colors
- [ ] All 120 points labeled with first 4 words
- [ ] All output files saved
- [ ] Complete documentation package delivered

---

**Next Steps**: Proceed to Phase 2 - Data Loading
