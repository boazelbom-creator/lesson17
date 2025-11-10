# Task Checklist
## 3D Behavioral Text Visualization using PCA and t-SNE

---

## Environment Setup

- [x] Create project directory structure
- [x] Create `src/`, `outputs/`, `data/` directories
- [x] Create virtual environment (`venv/`)
- [x] Create `requirements.txt`
- [x] Install all dependencies (numpy, gensim, matplotlib, scikit-learn, scipy)
- [x] Create PRD.md
- [x] Create PLANNING.md
- [ ] Create TASKS.md (this file)
- [ ] Create README.md
- [ ] Create CLAUDE.md

---

## Data Loading Module (`src/data_loader.py`)

- [ ] Create `src/__init__.py`
- [ ] Create `src/data_loader.py`
- [ ] Implement `load_sentences()` function
  - [ ] Read JSON file from lesson16
  - [ ] Extract `text` fields
  - [ ] Extract `category` fields
  - [ ] Return as tuple (sentences, categories)
- [ ] Add error handling for missing file
- [ ] Validate 120 sentences loaded
- [ ] Validate 4 categories present (human, cat, dog, fish)
- [ ] Add type hints
- [ ] Add docstrings
- [ ] Test data loading independently

---

## Vectorization Module (`src/vectorizer.py`)

- [ ] Create `src/vectorizer.py`
- [ ] Implement `tokenize_sentences()` function
  - [ ] Split sentences into words
  - [ ] Handle punctuation and lowercase
  - [ ] Return list of tokenized sentences
- [ ] Implement `train_word2vec()` function
  - [ ] Configure Word2Vec parameters
  - [ ] Set random seed for reproducibility
  - [ ] Train model on tokenized corpus
  - [ ] Return trained model
- [ ] Implement `sentence_to_vector()` function
  - [ ] Average word vectors for sentence
  - [ ] Handle out-of-vocabulary words
  - [ ] Return sentence vector
- [ ] Implement `vectorize_all_sentences()` function
  - [ ] Tokenize all sentences
  - [ ] Train Word2Vec model
  - [ ] Generate vector for each sentence
  - [ ] Return matrix of shape (120, embedding_dim)
- [ ] Add progress indicators for training
- [ ] Add type hints
- [ ] Add docstrings
- [ ] Test vectorization with sample sentences

---

## Manual PCA Module (`src/pca_manual.py`)

### Standardization
- [ ] Create `src/pca_manual.py`
- [ ] Implement `standardize()` function
  - [ ] Calculate mean per feature
  - [ ] Calculate std per feature
  - [ ] Apply z-score normalization: (x - μ) / σ
  - [ ] Validate result: mean ≈ 0, std ≈ 1
  - [ ] Return standardized matrix

### Mean Centering
- [ ] Implement `center_data()` function
  - [ ] Calculate mean per feature
  - [ ] Subtract mean from each feature
  - [ ] Return centered data and means

### Covariance Matrix
- [ ] Implement `compute_covariance_matrix()` function
  - [ ] Use formula: Cov = (X^T @ X) / (n-1)
  - [ ] Verify matrix is symmetric
  - [ ] Return covariance matrix

### Eigendecomposition
- [ ] Implement eigenvalue/eigenvector computation
  - [ ] Use `np.linalg.eigh()` for symmetric matrix
  - [ ] Sort eigenvalues in descending order
  - [ ] Sort eigenvectors to match eigenvalues
  - [ ] Verify eigenvectors are orthogonal

### Component Selection and Projection
- [ ] Implement component selection
  - [ ] Select top 3 eigenvectors
  - [ ] Create projection matrix
- [ ] Implement data projection
  - [ ] Multiply centered data by projection matrix
  - [ ] Verify output shape: (120, 3)

### Explained Variance
- [ ] Implement `compute_explained_variance()` function
  - [ ] Calculate variance ratio for each component
  - [ ] Calculate cumulative variance
  - [ ] Format as percentages
  - [ ] Return array of 3 variance ratios

### Integration
- [ ] Implement `compute_pca()` master function
  - [ ] Standardize input data
  - [ ] Center data
  - [ ] Compute covariance matrix
  - [ ] Perform eigendecomposition
  - [ ] Select top 3 components
  - [ ] Project data to 3D
  - [ ] Calculate explained variance
  - [ ] Return dict with all results

### Validation
- [ ] Compare with sklearn PCA
  - [ ] Import sklearn.decomposition.PCA
  - [ ] Run both implementations
  - [ ] Check correlation of principal components
  - [ ] Check explained variance ratios match
  - [ ] Document any differences

### Documentation
- [ ] Add type hints to all functions
- [ ] Add docstrings with formulas
- [ ] Add inline comments for math steps
- [ ] Document validation results

---

## t-SNE Module (`src/tsne_visualizer.py`)

- [ ] Create `src/tsne_visualizer.py`
- [ ] Implement `apply_tsne()` function
  - [ ] Import sklearn.manifold.TSNE
  - [ ] Configure t-SNE parameters:
    - [ ] n_components=3
    - [ ] perplexity=30
    - [ ] n_iter=1000
    - [ ] random_state=42
    - [ ] learning_rate='auto'
    - [ ] metric='euclidean'
    - [ ] verbose=1
  - [ ] Apply fit_transform()
  - [ ] Validate output shape: (120, 3)
  - [ ] Return 3D coordinates
- [ ] Add type hints
- [ ] Add docstrings
- [ ] Test with sample data

---

## Plotting Module (`src/plotter.py`)

### Helper Functions
- [ ] Create `src/plotter.py`
- [ ] Implement `get_first_n_words()` function
  - [ ] Split sentence by spaces
  - [ ] Take first n words
  - [ ] Join back into string
  - [ ] Handle sentences with < n words

- [ ] Define color mapping dictionary
  - [ ] human: blue
  - [ ] cat: red
  - [ ] dog: green
  - [ ] fish: orange

### Main Plotting Function
- [ ] Implement `create_3d_plot()` function
  - [ ] Create figure and 3D axes
  - [ ] Set figure size (14, 10)
  - [ ] Loop through each category:
    - [ ] Create mask for category
    - [ ] Plot scatter points with category color
    - [ ] Set marker size, alpha, edge colors
  - [ ] Add text labels for all points:
    - [ ] Extract first 4 words of each sentence
    - [ ] Position at (x, y, z) coordinates
    - [ ] Set small font size (6pt)
    - [ ] Set alpha for readability
  - [ ] Set axis labels (pass as parameters)
  - [ ] Set plot title
  - [ ] Add legend with category colors
  - [ ] Add grid for depth perception
  - [ ] If explained variance provided (PCA):
    - [ ] Format variance text
    - [ ] Add text box to plot
    - [ ] Position in corner
  - [ ] Apply tight layout
  - [ ] Return figure object

### Styling
- [ ] Configure font sizes appropriately
- [ ] Set marker properties (size, alpha, edges)
- [ ] Configure legend placement
- [ ] Set grid properties
- [ ] Test label readability

### Documentation
- [ ] Add type hints
- [ ] Add docstrings
- [ ] Document color scheme
- [ ] Add usage examples

---

## Main Script (`main.py`)

- [ ] Create `main.py` in project root
- [ ] Add shebang line (`#!/usr/bin/env python3`)
- [ ] Import all required modules
- [ ] Implement `main()` function:
  - [ ] Print welcome banner
  - [ ] **Step 1**: Load sentences
    - [ ] Call `load_sentences()`
    - [ ] Print confirmation with count
    - [ ] Print categories found
  - [ ] **Step 2**: Vectorize sentences
    - [ ] Call `vectorize_all_sentences()`
    - [ ] Print vector matrix shape
    - [ ] Time the operation
  - [ ] **Step 3**: Apply PCA
    - [ ] Call `compute_pca()`
    - [ ] Print 3D shape
    - [ ] Print explained variance for each PC
    - [ ] Print cumulative variance
  - [ ] **Step 4**: Apply t-SNE
    - [ ] Call `apply_tsne()`
    - [ ] Print 3D shape
    - [ ] Time the operation
  - [ ] **Step 5**: Create PCA plot
    - [ ] Call `create_3d_plot()` with PCA data
    - [ ] Save figure to outputs/pca_3d_plot.png
    - [ ] Set DPI to 300
    - [ ] Print confirmation
  - [ ] **Step 6**: Create t-SNE plot
    - [ ] Call `create_3d_plot()` with t-SNE data
    - [ ] Save figure to outputs/tsne_3d_plot.png
    - [ ] Set DPI to 300
    - [ ] Print confirmation
  - [ ] Save numerical outputs:
    - [ ] Save PCA vectors to .npy file
    - [ ] Save t-SNE vectors to .npy file
  - [ ] Print completion banner
- [ ] Add `if __name__ == "__main__"` guard
- [ ] Add error handling
- [ ] Add timing for each phase

---

## Testing and Validation

### Unit Tests
- [ ] Test data loading
  - [ ] Correct number of sentences
  - [ ] Correct categories
  - [ ] No missing data
- [ ] Test vectorization
  - [ ] Correct output shape
  - [ ] No NaN values
  - [ ] All vectors have same dimension
- [ ] Test PCA standardization
  - [ ] Mean ≈ 0 for all features
  - [ ] Std ≈ 1 for all features
- [ ] Test covariance matrix
  - [ ] Matrix is symmetric
  - [ ] Matrix is positive semi-definite
- [ ] Test eigendecomposition
  - [ ] Eigenvalues are real
  - [ ] Eigenvalues in descending order
  - [ ] Eigenvectors are orthogonal
- [ ] Test PCA projection
  - [ ] Output shape is (120, 3)
  - [ ] No NaN values
- [ ] Test explained variance
  - [ ] All values between 0 and 1
  - [ ] Sum ≤ 1.0

### Integration Tests
- [ ] Run complete pipeline end-to-end
- [ ] Verify all output files created
- [ ] Verify plots contain 120 points
- [ ] Verify 4 colors in plots
- [ ] Verify labels are present

### Validation Tests
- [ ] Compare manual PCA with sklearn
  - [ ] Correlation > 0.99 for each PC
  - [ ] Explained variance matches
- [ ] Visual inspection of plots
  - [ ] All points visible
  - [ ] Colors distinct
  - [ ] Labels readable
  - [ ] No excessive overlap

### Performance Tests
- [ ] Measure runtime of each phase
- [ ] Verify total runtime < 5 minutes
- [ ] Check memory usage < 2GB

---

## Documentation

### README.md
- [ ] Create README.md
- [ ] Add project title and description
- [ ] Add features list
- [ ] Add installation instructions:
  - [ ] Python version requirement
  - [ ] Virtual environment setup
  - [ ] Dependency installation
- [ ] Add usage instructions:
  - [ ] How to run main.py
  - [ ] Expected outputs
  - [ ] Output file descriptions
- [ ] Add project structure diagram
- [ ] Add results interpretation guide
- [ ] Add dependencies list
- [ ] Add examples of output
- [ ] Add troubleshooting section
- [ ] Add license information

### CLAUDE.md
- [ ] Create CLAUDE.md
- [ ] Add project context
  - [ ] Relationship to lesson16
  - [ ] Development timeline
  - [ ] Initial requirements
- [ ] Document design decisions
  - [ ] Why manual PCA implementation
  - [ ] Why Word2Vec vs other embeddings
  - [ ] Why these specific parameters
  - [ ] Library choices
- [ ] Add mathematical foundations
  - [ ] PCA theory overview
  - [ ] t-SNE theory overview
  - [ ] When to use each method
  - [ ] Trade-offs between methods
- [ ] Document implementation challenges
  - [ ] Numerical stability issues
  - [ ] Label overlap solutions
  - [ ] Color scheme rationale
  - [ ] Performance optimizations
- [ ] Add testing strategy
  - [ ] Validation approach
  - [ ] Comparison methodology
  - [ ] Quality criteria
- [ ] Document performance considerations
  - [ ] Runtime complexity analysis
  - [ ] Memory usage
  - [ ] Scalability notes
- [ ] List future enhancements
  - [ ] Interactive plots with plotly
  - [ ] Animation capabilities
  - [ ] Additional DR methods (UMAP, etc.)
  - [ ] Parameter tuning tools

### Code Comments
- [ ] Add file-level docstrings to all modules
- [ ] Add function docstrings (Google style)
- [ ] Add type hints to all functions
- [ ] Add inline comments for complex math
- [ ] Add usage examples in docstrings

---

## Output Files Checklist

- [ ] `outputs/pca_3d_plot.png` - PCA visualization
- [ ] `outputs/tsne_3d_plot.png` - t-SNE visualization
- [ ] `outputs/pca_vectors.npy` - PCA 3D coordinates
- [ ] `outputs/tsne_vectors.npy` - t-SNE 3D coordinates
- [ ] `requirements.txt` - Dependency list
- [ ] `PRD.md` - Product requirements
- [ ] `README.md` - User documentation
- [ ] `CLAUDE.md` - Development notes
- [ ] `PLANNING.md` - Implementation plan
- [ ] `TASKS.md` - This checklist

---

## Quality Checklist

### Code Quality
- [ ] All functions have type hints
- [ ] All functions have docstrings
- [ ] Code follows PEP 8 style guide
- [ ] No unused imports
- [ ] No magic numbers (use constants)
- [ ] Meaningful variable names
- [ ] Proper error handling

### Documentation Quality
- [ ] All markdown files complete
- [ ] No spelling errors
- [ ] Consistent formatting
- [ ] Code examples are correct
- [ ] Links work properly

### Output Quality
- [ ] Plots are high resolution (300 DPI)
- [ ] All 120 points visible
- [ ] 4 distinct colors
- [ ] Labels readable
- [ ] Legends clear
- [ ] Axes labeled correctly
- [ ] Titles descriptive

### Reproducibility
- [ ] Random seeds set
- [ ] Requirements.txt complete
- [ ] All file paths relative or documented
- [ ] Instructions are clear
- [ ] Can run on fresh environment

---

## Final Deliverables

- [ ] Complete source code in `src/`
- [ ] Working `main.py` script
- [ ] All output visualizations
- [ ] Complete documentation package
- [ ] Tested and validated implementation
- [ ] Clean git repository (if using version control)

---

## Status Summary

**Completed**: 7 tasks
**Remaining**: ~120 tasks
**Current Phase**: Documentation (Phase 1 complete)
**Next Phase**: Data Loading Module

---

**Last Updated**: 2025-11-10
