# 3D Behavioral Text Visualization
## Using PCA and t-SNE for Dimensionality Reduction

---

## Overview

This project visualizes 120 behavioral sentences (describing humans, cats, dogs, and fish) in 3D space using two different dimensionality reduction techniques:

1. **PCA (Principal Component Analysis)** - Implemented manually using only NumPy
2. **t-SNE (t-Distributed Stochastic Neighbor Embedding)** - Using scikit-learn

The project demonstrates how different dimensionality reduction methods can reveal patterns in text embeddings and provides an educational implementation of PCA mathematics from scratch.

---

## Features

- **Manual PCA Implementation**: Complete PCA algorithm using only NumPy operations
  - Standardization (z-score normalization)
  - Mean centering
  - Covariance matrix computation
  - Eigendecomposition
  - Component selection and projection
  - Explained variance calculation

- **Word2Vec Embeddings**: Converts sentences to semantic vectors using Gensim

- **t-SNE Visualization**: Non-linear dimensionality reduction for comparison

- **3D Interactive Plots**:
  - 120 data points colored by category (human, cat, dog, fish)
  - Text labels showing first 4 words of each sentence
  - Explained variance ratios (for PCA)
  - High-resolution output (300 DPI)

- **Comprehensive Documentation**: Complete planning, tasks, and development notes

---

## Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment support

### Setup Instructions

1. **Clone or navigate to the project directory**:
```bash
cd /path/to/lesson17
```

2. **Create a virtual environment**:
```bash
python3 -m venv venv
```

3. **Activate the virtual environment**:

On Linux/Mac:
```bash
source venv/bin/activate
```

On Windows:
```bash
venv\Scripts\activate
```

4. **Install dependencies**:
```bash
pip install -r requirements.txt
```

This will install:
- numpy (>=1.24.0) - Numerical computing
- gensim (>=4.3.0) - Word2Vec embeddings
- matplotlib (>=3.7.0) - Plotting
- scikit-learn (>=1.3.0) - t-SNE implementation
- scipy (>=1.11.0) - Scientific computing

---

## Usage

### Running the Complete Pipeline

Simply execute the main script:

```bash
python main.py
```

### Expected Output

The script will:

1. **Load Data**: Read 120 sentences from `../lesson16/data/training_sentences.json`
2. **Vectorize**: Convert sentences to numerical vectors using Word2Vec
3. **Apply PCA**: Reduce to 3D using manual NumPy implementation
4. **Apply t-SNE**: Reduce to 3D using scikit-learn
5. **Generate Plots**: Create and save two 3D visualizations
6. **Save Results**: Export 3D coordinates as NumPy arrays

### Output Files

After running, you'll find these files in the `outputs/` directory:

- `pca_3d_plot.png` - PCA 3D scatter plot with labels
- `tsne_3d_plot.png` - t-SNE 3D scatter plot with labels
- `pca_vectors.npy` - PCA 3D coordinates (120 x 3 NumPy array)
- `tsne_vectors.npy` - t-SNE 3D coordinates (120 x 3 NumPy array)

### Visualizations

#### PCA 3D Projection
![PCA 3D Visualization](outputs/pca_3d_plot.png)

#### t-SNE 3D Projection
![t-SNE 3D Visualization](outputs/tsne_3d_plot.png)

### Console Output Example

```
======================================================================
3D Behavioral Text Visualization using PCA and t-SNE
======================================================================

[1/6] Loading sentences from lesson16...
✓ Loaded 120 sentences
  Categories: {'human', 'cat', 'dog', 'fish'}

[2/6] Vectorizing sentences using Word2Vec...
✓ Generated vectors of shape (120, 100)

[3/6] Applying manual PCA (NumPy only)...
✓ Reduced to 3D: (120, 3)
  Explained Variance:
    PC1: 25.43%
    PC2: 18.76%
    PC3: 12.91%
    Total: 57.10%

[4/6] Applying t-SNE...
[t-SNE] Iteration 250: error = 0.5234
[t-SNE] Iteration 500: error = 0.4123
[t-SNE] Iteration 750: error = 0.3876
[t-SNE] Iteration 1000: error = 0.3654
✓ t-SNE completed: (120, 3)

[5/6] Creating PCA visualization...
✓ Saved: outputs/pca_3d_plot.png

[6/6] Creating t-SNE visualization...
✓ Saved: outputs/tsne_3d_plot.png

✓ Saved 3D coordinates to outputs/

======================================================================
Pipeline completed successfully!
======================================================================
```

---

## Project Structure

```
lesson17/
├── src/
│   ├── __init__.py              # Package initialization
│   ├── data_loader.py           # Load sentences from lesson16
│   ├── vectorizer.py            # Word2Vec sentence embedding
│   ├── pca_manual.py            # Manual PCA implementation (NumPy only)
│   ├── tsne_visualizer.py       # t-SNE wrapper
│   └── plotter.py               # 3D visualization utilities
├── outputs/
│   ├── pca_3d_plot.png          # PCA visualization
│   ├── tsne_3d_plot.png         # t-SNE visualization
│   ├── pca_vectors.npy          # PCA 3D coordinates
│   └── tsne_vectors.npy         # t-SNE 3D coordinates
├── venv/                        # Virtual environment (created during setup)
├── main.py                      # Main execution script
├── requirements.txt             # Python dependencies
├── PRD.md                       # Product Requirements Document
├── README.md                    # This file
├── CLAUDE.md                    # AI assistant development notes
├── PLANNING.md                  # Implementation roadmap
└── TASKS.md                     # Detailed task checklist
```

---

## Understanding the Results

### PCA Visualization

**What you're seeing**:
- Each point represents one sentence
- Colors indicate behavioral categories:
  - Blue: Human behaviors
  - Red: Cat behaviors
  - Green: Dog behaviors
  - Orange: Fish behaviors
- Text labels show the first 4 words of each sentence

**Interpreting the axes**:
- **PC1 (Principal Component 1)**: Direction of maximum variance
- **PC2 (Principal Component 2)**: Second-most variance (orthogonal to PC1)
- **PC3 (Principal Component 3)**: Third-most variance (orthogonal to PC1 and PC2)

**Explained Variance**:
The percentages show how much of the original information is retained:
- Higher percentages = better representation
- Total typically 50-70% for 3 components is good for visualization
- If categories cluster together, it indicates semantic similarity

### t-SNE Visualization

**What you're seeing**:
- Similar to PCA, but uses non-linear transformation
- Better at preserving local structure (nearby points in high-D stay nearby in 3D)
- May show tighter clusters than PCA

**Key Differences from PCA**:
- t-SNE focuses on preserving neighborhoods, not global structure
- Distances between clusters are less meaningful
- Better for finding hidden patterns
- No explained variance (non-linear transformation)

### Comparing the Two

**Use PCA when**:
- You want to understand which features contribute most
- You need interpretable axes
- You want to know how much variance is captured
- You need linear, reproducible results

**Use t-SNE when**:
- You want to find clusters and patterns
- Local structure is more important than global structure
- You're primarily interested in visualization
- You can accept some randomness in results

---

## Technical Details

### Word2Vec Configuration

```python
vector_size=100      # Embedding dimension
window=5             # Context window size
min_count=1          # Include all words
sg=0                 # Use CBOW (faster)
epochs=100           # Training iterations
seed=42              # For reproducibility
```

### PCA Algorithm Steps

1. **Standardization**: `z = (x - μ) / σ`
2. **Mean Centering**: `X_centered = X - mean(X)`
3. **Covariance Matrix**: `Cov = (X^T @ X) / (n-1)`
4. **Eigendecomposition**: `eigenvalues, eigenvectors = eig(Cov)`
5. **Sort Components**: Descending by eigenvalue
6. **Project Data**: `X_3d = X_centered @ eigenvectors[:, :3]`

### t-SNE Parameters

```python
n_components=3       # Target dimensions
perplexity=30        # Balance local/global structure
n_iter=1000          # Optimization iterations
random_state=42      # For reproducibility
learning_rate='auto' # Adaptive learning rate
```

---

## Troubleshooting

### Issue: "FileNotFoundError: Data file not found"

**Solution**: Ensure `lesson16/data/training_sentences.json` exists at the correct relative path.

```bash
# Check if file exists
ls ../lesson16/data/training_sentences.json
```

### Issue: "Module not found" errors

**Solution**: Make sure virtual environment is activated and dependencies are installed.

```bash
source venv/bin/activate  # Activate environment
pip install -r requirements.txt  # Reinstall dependencies
```

### Issue: Plots have overlapping labels

**Solution**: This is expected with 120 labeled points in 3D. Consider:
- Viewing the saved PNG files at high zoom
- Using interactive plotting (modify plotter.py to use plotly)
- Reducing label font size in `src/plotter.py`

### Issue: t-SNE results vary between runs

**Solution**: t-SNE has some randomness despite fixed seed. This is normal. The overall patterns should be similar.

### Issue: Low explained variance in PCA

**Solution**: This is expected for text data. Semantic meaning is distributed across many dimensions. 50-70% is typical and acceptable for visualization.

---

## Performance

**Expected Runtime** (on modern laptop):
- Data loading: < 1 second
- Vectorization (Word2Vec): ~20-30 seconds
- PCA computation: < 5 seconds
- t-SNE computation: ~30-60 seconds
- Visualization: < 10 seconds
- **Total**: ~1-2 minutes

**Memory Usage**: < 1 GB RAM

---

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| numpy | >=1.24.0 | Numerical operations, manual PCA |
| gensim | >=4.3.0 | Word2Vec model training |
| matplotlib | >=3.7.0 | 2D and 3D plotting |
| scikit-learn | >=1.3.0 | t-SNE implementation |
| scipy | >=1.11.0 | Scientific computing utilities |

---

## Educational Value

This project is excellent for learning:

1. **Dimensionality Reduction**: Hands-on understanding of PCA mathematics
2. **Text Embeddings**: How to convert text to numerical representations
3. **Data Visualization**: Creating publication-quality 3D plots
4. **NumPy Operations**: Matrix operations, eigendecomposition, linear algebra
5. **ML Pipeline**: End-to-end machine learning workflow
6. **Comparative Analysis**: Understanding trade-offs between different methods

---

## Future Enhancements

- [ ] Interactive 3D plots using Plotly
- [ ] Animation showing t-SNE iterations
- [ ] Additional dimensionality reduction (UMAP, Isomap)
- [ ] Parameter tuning interface
- [ ] Cluster analysis metrics
- [ ] Export to interactive HTML
- [ ] Jupyter notebook tutorial

---

## License

This project is for educational purposes. Feel free to use and modify.

---

## Acknowledgments

Built upon the behavioral text dataset from lesson16: Behavioral Text Clustering and Classification project.

Developed with assistance from Claude AI (Anthropic).

---

## Contact

For questions or issues, please refer to the documentation files:
- `PLANNING.md` - Implementation details
- `TASKS.md` - Task breakdown
- `CLAUDE.md` - Development notes and decisions

---

**Happy Visualizing! 📊✨**
