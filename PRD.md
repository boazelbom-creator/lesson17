# Product Requirements Document (PRD)
## 3D Behavioral Text Visualization using PCA and t-SNE

---

## 1. Project Overview

### 1.1 Purpose
Create a comprehensive visualization system that transforms behavioral text descriptions into 3D vector space representations using two different dimensionality reduction techniques: Principal Component Analysis (PCA) and t-Distributed Stochastic Neighbor Embedding (t-SNE).

### 1.2 Background
Building upon the existing behavioral text clustering project (lesson16), this project focuses on advanced visualization techniques to understand how sentence embeddings cluster in reduced dimensional space. The project will process 120 pre-generated sentences describing behaviors of four categories: humans, cats, dogs, and fish.

### 1.3 Scope
- Implement PCA from scratch using only NumPy
- Implement t-SNE visualization using existing libraries
- Generate interactive 3D visualizations
- Create comprehensive documentation
- Provide comparative analysis between PCA and t-SNE approaches

---

## 2. Objectives

### 2.1 Primary Objectives
1. **Manual PCA Implementation**: Demonstrate deep understanding of dimensionality reduction by implementing PCA mathematics from scratch
2. **Comparative Visualization**: Provide side-by-side comparison of PCA vs t-SNE for behavioral text analysis
3. **Educational Value**: Create clear documentation that explains the mathematical foundations and practical applications
4. **Reproducibility**: Ensure all results can be replicated through proper environment management and random seed control

### 2.2 Success Criteria
- Successfully reduce 120 high-dimensional sentence vectors to 3D space
- Achieve clear visual separation between behavioral categories
- Generate explained variance ratio showing information retention
- Create publication-quality visualizations with proper labeling
- Complete comprehensive documentation package

---

## 3. Data Specifications

### 3.1 Input Data
- **Source**: `lesson16/data/training_sentences.json`
- **Total Sentences**: 120
- **Categories**: 4 (human, cat, dog, fish)
- **Distribution**: 30 sentences per category
- **Format**: JSON array with `text` and `category` fields

### 3.2 Data Processing Pipeline
1. Load sentences from existing dataset
2. Tokenize text into individual words
3. Generate word embeddings using Word2Vec
4. Aggregate word vectors to create sentence-level vectors
5. Apply standardization (z-score normalization)

---

## 4. Technical Requirements

### 4.1 Programming Environment
- **Language**: Python 3.8+
- **Environment Management**: Virtual environment (venv)
- **Project Location**: `/mnt/c/courseAI/lesson17/`

### 4.2 Library Dependencies

#### Core Libraries
- `numpy` - Mathematical operations and PCA implementation
- `gensim` - Word2Vec model training and inference
- `matplotlib` - 2D and 3D visualization
- `mpl_toolkits.mplot3d` - 3D plotting capabilities

#### Optional Libraries
- `scikit-learn` - t-SNE implementation
- `pandas` - Data manipulation and analysis (if needed)

### 4.3 Constraints and Restrictions
- **PCA Implementation**: Must use ONLY NumPy (no sklearn for PCA)
- **t-SNE Implementation**: No restrictions, may use any library
- **Visualization**: Use matplotlib for consistency

---

## 5. Feature Specifications

### 5.1 PCA Implementation (Manual)

#### 5.1.1 Preprocessing
**Feature**: Sentence Vectorization
- **Input**: 120 text sentences
- **Process**:
  - Tokenize sentences into words
  - Train Word2Vec model on corpus
  - Generate sentence vectors by averaging word embeddings
- **Output**: Matrix of shape (120, embedding_dim)

**Feature**: Standardization
- **Process**: Scale each feature to have mean=0 and std=1
- **Formula**: `z = (x - μ) / σ`
- **Validation**: Verify mean ≈ 0 and std ≈ 1 for each feature

#### 5.1.2 PCA Algorithm Steps
**Step 1: Mean Centering**
- Subtract mean of each feature from all vectors
- Formula: `X_centered = X - mean(X, axis=0)`

**Step 2: Covariance Matrix**
- Construct covariance matrix: `Cov = (X_centered.T @ X_centered) / (n-1)`
- Captures how features vary together
- Output shape: (embedding_dim, embedding_dim)

**Step 3: Eigendecomposition**
- Compute eigenvalues and eigenvectors: `eigenvalues, eigenvectors = np.linalg.eig(Cov)`
- Eigenvectors represent principal component directions
- Eigenvalues represent variance explained by each component

**Step 4: Component Selection**
- Sort eigenvectors by eigenvalues (descending order)
- Select top 3 eigenvectors (PC1, PC2, PC3)
- These form the projection matrix

**Step 5: Dimensionality Reduction**
- Project data onto 3D space: `X_3d = X_centered @ eigenvectors[:, :3]`
- Output shape: (120, 3)

**Step 6: Explained Variance Calculation**
- Formula: `explained_variance_ratio = eigenvalues[:3] / sum(eigenvalues)`
- Report as percentage for each component and cumulative total

#### 5.1.3 Visualization Requirements
**3D Scatter Plot**
- **Data Points**: 120 colored spheres/balls
- **Color Mapping**:
  - Human: Blue
  - Cat: Red
  - Dog: Green
  - Fish: Yellow/Orange
- **Marker Size**: Small (appropriate for 120 points)
- **Marker Style**: Filled circles/spheres

**Text Labels**
- **Content**: First 4 WORDS of each sentence
- **Examples**:
  - "The playful puppy rolled around..." → "The playful puppy rolled"
  - "Humans show creativity in problem-solving..." → "Humans show creativity in"
  - "Fish swim in synchronized patterns..." → "Fish swim in synchronized"
- **Font Size**: Small (6-8pt to avoid overlap)
- **Position**: Adjacent to corresponding data point
- **Color**: Match category color or use black for readability

**Plot Aesthetics**
- **Title**: "PCA: 3D Projection of Behavioral Sentences"
- **Axis Labels**: "PC1", "PC2", "PC3"
- **Legend**: Show category colors with labels
- **Grid**: Optional, for depth perception
- **Background**: White or light color for clarity

**Variance Information**
- Display explained variance ratio prominently
- Format: "Explained Variance: PC1=XX.X%, PC2=XX.X%, PC3=XX.X%, Total=XX.X%"
- Position: Title area or annotation box

### 5.2 t-SNE Implementation

#### 5.2.1 Algorithm Configuration
**Parameters**:
- `n_components=3` - Reduce to 3 dimensions
- `perplexity=30` - Balance local/global structure (adjustable: 5-50)
- `n_iter=1000` - Iterations for convergence
- `random_state=42` - Reproducibility
- `learning_rate='auto'` or 200 - Optimization step size
- `metric='euclidean'` - Distance metric

#### 5.2.2 Processing Steps
1. Load same preprocessed sentence vectors used for PCA
2. Apply t-SNE transformation using `sklearn.manifold.TSNE`
3. Output 3D coordinates for 120 sentences

#### 5.2.3 Visualization Requirements
**3D Scatter Plot**
- Same visual specifications as PCA plot
- **Title**: "t-SNE: 3D Projection of Behavioral Sentences"
- **Axis Labels**: "t-SNE 1", "t-SNE 2", "t-SNE 3"
- **Text Labels**: First 4 WORDS of each sentence (same as PCA)
- All other requirements identical to PCA visualization

#### 5.2.4 Comparison Metrics
- Visual clustering quality
- Category separation clarity
- Computational time difference
- Interpretability of axes

### 5.3 Code Organization

#### 5.3.1 Module Structure
```
lesson17/
├── src/
│   ├── __init__.py
│   ├── data_loader.py       # Load sentences from lesson16
│   ├── vectorizer.py        # Word2Vec and sentence vectorization
│   ├── pca_manual.py        # Manual PCA implementation (NumPy only)
│   ├── tsne_visualizer.py   # t-SNE implementation
│   └── plotter.py           # 3D visualization utilities
├── outputs/
│   ├── pca_3d_plot.png
│   ├── tsne_3d_plot.png
│   ├── pca_vectors.npy
│   └── tsne_vectors.npy
├── venv/                    # Virtual environment
├── requirements.txt
├── main.py                  # Main execution script
├── PRD.md                   # This document
├── README.md
├── CLAUDE.md
├── PLANNING.md
└── TASKS.md
```

#### 5.3.2 Code Quality Standards
- **Type Hints**: Use Python type annotations
- **Docstrings**: Google-style docstrings for all functions
- **Comments**: Explain mathematical steps clearly
- **Error Handling**: Validate inputs and provide meaningful errors
- **Logging**: Track progress for long-running operations

---

## 6. Documentation Requirements

### 6.1 README.md
**Purpose**: User-facing documentation

**Required Sections**:
1. **Project Title and Description**
2. **Features**
   - Manual PCA implementation
   - t-SNE visualization
   - 3D interactive plots
3. **Installation Instructions**
   - Virtual environment setup
   - Dependency installation
4. **Usage Guide**
   - How to run the main script
   - Command-line arguments (if any)
   - Expected outputs
5. **Project Structure**
   - Directory tree with explanations
6. **Results Interpretation**
   - How to read the visualizations
   - Understanding explained variance
7. **Dependencies**
   - List of required libraries with versions
8. **Requirements**
   - Python version
   - System requirements

### 6.2 CLAUDE.md
**Purpose**: AI assistant development notes

**Required Sections**:
1. **Project Context**
   - Relationship to lesson16
   - Development timeline
2. **Design Decisions**
   - Why manual PCA implementation
   - Library choices for t-SNE
   - Visualization approach
3. **Mathematical Foundations**
   - PCA theory explanation
   - t-SNE theory explanation
   - When to use each method
4. **Implementation Challenges**
   - Numerical stability in eigendecomposition
   - Label overlap handling
   - Color scheme selection
5. **Testing Strategy**
   - Validation of PCA mathematics
   - Comparison with sklearn PCA (for verification)
   - Visual inspection criteria
6. **Performance Considerations**
   - Runtime complexity
   - Memory usage
7. **Future Enhancements**
   - Interactive 3D plots (plotly)
   - Animation of iterations
   - Additional dimensionality reduction methods (UMAP)

### 6.3 PLANNING.md
**Purpose**: Implementation roadmap

**Required Sections**:
1. **Phase 1: Environment Setup**
   - Create directory structure
   - Set up virtual environment
   - Install dependencies
2. **Phase 2: Data Loading**
   - Read sentences from lesson16
   - Validate data integrity
3. **Phase 3: Vectorization**
   - Implement tokenization
   - Train Word2Vec model
   - Generate sentence vectors
4. **Phase 4: PCA Implementation**
   - Standardization
   - Mean centering
   - Covariance matrix
   - Eigendecomposition
   - Projection
5. **Phase 5: t-SNE Implementation**
   - Configure parameters
   - Apply transformation
6. **Phase 6: Visualization**
   - Create 3D plots
   - Add labels and annotations
   - Save outputs
7. **Phase 7: Documentation**
   - Write all markdown files
   - Add code comments
8. **Phase 8: Testing and Validation**
   - Verify PCA mathematics
   - Compare results
   - Visual quality check

### 6.4 TASKS.md
**Purpose**: Granular task checklist

**Format**: Markdown checklist with status indicators

**Categories**:
- [ ] Setup tasks
- [ ] Data processing tasks
- [ ] Algorithm implementation tasks
- [ ] Visualization tasks
- [ ] Documentation tasks
- [ ] Testing tasks

---

## 7. Validation and Testing

### 7.1 Mathematical Validation
**PCA Verification**:
- Compare manual implementation with sklearn PCA output
- Verify orthogonality of principal components: `PC_i.T @ PC_j ≈ 0` for i≠j
- Confirm explained variance sums to 100% (or close due to truncation)
- Check that transformed data has zero mean

### 7.2 Visual Validation
**Quality Checks**:
- Verify all 120 points are plotted
- Confirm 4 distinct colors appear
- Check that labels (first 4 words) don't obscure data points excessively
- Ensure axis scaling is appropriate
- Validate legend accuracy

### 7.3 Code Testing
**Unit Tests**:
- Test data loading from lesson16
- Test vectorization produces correct shapes
- Test standardization achieves mean=0, std=1
- Test covariance matrix is symmetric
- Test eigendecomposition produces real eigenvalues

### 7.4 Integration Testing
**End-to-End**:
- Run complete pipeline from data load to visualization
- Verify both PCA and t-SNE complete successfully
- Check all output files are created
- Validate documentation completeness

---

## 8. Performance Requirements

### 8.1 Computational Performance
- **Data Loading**: < 1 second
- **Vectorization**: < 30 seconds (Word2Vec training)
- **PCA Computation**: < 5 seconds
- **t-SNE Computation**: < 60 seconds
- **Visualization**: < 10 seconds
- **Total Runtime**: < 2 minutes

### 8.2 Memory Requirements
- **Peak Memory Usage**: < 2 GB
- **Output File Sizes**: < 10 MB combined

### 8.3 Scalability Considerations
- Code should handle different numbers of sentences (tested with 120)
- Should work with different embedding dimensions
- Should support different numbers of categories

---

## 9. Deliverables

### 9.1 Code Deliverables
- [ ] Complete Python source code in `src/` directory
- [ ] Main execution script (`main.py`)
- [ ] Virtual environment configuration
- [ ] `requirements.txt` with all dependencies

### 9.2 Output Deliverables
- [ ] PCA 3D visualization (PNG/PDF)
- [ ] t-SNE 3D visualization (PNG/PDF)
- [ ] Saved 3D coordinates (NumPy arrays)
- [ ] Explained variance report (text file or in visualization)

### 9.3 Documentation Deliverables
- [ ] PRD.md (this document)
- [ ] README.md
- [ ] CLAUDE.md
- [ ] PLANNING.md
- [ ] TASKS.md

### 9.4 Optional Deliverables
- [ ] Jupyter notebook with step-by-step walkthrough
- [ ] Interactive HTML visualization (using plotly)
- [ ] Comparison report (PCA vs t-SNE analysis)

---

## 10. Success Metrics

### 10.1 Technical Success
- ✓ PCA implemented using only NumPy
- ✓ Explained variance ratio calculated correctly
- ✓ Both visualizations generated successfully
- ✓ All 120 sentences visible in plots
- ✓ Category colors clearly distinguished

### 10.2 Visual Quality
- ✓ Clear separation between behavioral categories (if present)
- ✓ Readable text labels (first 4 words) without excessive overlap
- ✓ Professional-quality plots suitable for presentation
- ✓ Informative titles, labels, and legends

### 10.3 Educational Value
- ✓ Code demonstrates understanding of PCA mathematics
- ✓ Documentation explains theory and implementation
- ✓ Comments clarify complex mathematical steps
- ✓ Comparison insights between PCA and t-SNE

### 10.4 Reproducibility
- ✓ Random seeds set for consistent results
- ✓ Virtual environment ensures dependency consistency
- ✓ Clear instructions allow others to replicate
- ✓ All data sources and versions documented

---

## 11. Assumptions and Dependencies

### 11.1 Assumptions
- The 120 sentences from lesson16 are accessible and unchanged
- Word2Vec will produce meaningful semantic embeddings
- 3 dimensions are sufficient for visualization purposes
- Matplotlib can handle 120 labeled 3D points without significant overlap

### 11.2 External Dependencies
- Access to `lesson16/data/training_sentences.json`
- Python 3.8+ environment
- Sufficient computational resources for Word2Vec training
- Display capability for saving plot images

### 11.3 Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Label overlap in 3D plot | Low readability | Use small font, adjust positions, consider interactive plot |
| Poor category separation | Unclear insights | Accept as data characteristic, document findings |
| Numerical instability in eigendecomposition | Incorrect PCA | Use `np.linalg.eigh` for symmetric matrices, validate results |
| Long t-SNE runtime | User impatience | Set reasonable n_iter, show progress, document expected time |
| Word2Vec underfitting | Poor embeddings | Ensure sufficient training iterations, validate embedding quality |

---

## 12. Timeline and Milestones

### 12.1 Development Phases
**Phase 1: Setup (10% of time)**
- Create directory structure
- Set up virtual environment
- Install dependencies
- **Milestone**: Environment ready for development

**Phase 2: Data and Vectorization (20% of time)**
- Load data from lesson16
- Implement tokenization
- Train Word2Vec
- Generate sentence vectors
- **Milestone**: Vector representations ready

**Phase 3: PCA Implementation (30% of time)**
- Implement all PCA steps manually
- Calculate explained variance
- Validate against sklearn
- **Milestone**: PCA working correctly

**Phase 4: t-SNE and Visualization (25% of time)**
- Implement t-SNE
- Create both 3D plots
- Add labels and formatting
- **Milestone**: Both visualizations complete

**Phase 5: Documentation (15% of time)**
- Write all markdown files
- Add code comments
- Create README
- **Milestone**: Complete documentation package

---

## 13. Glossary

**PCA (Principal Component Analysis)**: Linear dimensionality reduction technique that finds orthogonal axes of maximum variance

**t-SNE (t-Distributed Stochastic Neighbor Embedding)**: Non-linear dimensionality reduction technique optimized for visualization

**Eigenvalue**: Scalar that indicates the variance explained by an eigenvector (principal component)

**Eigenvector**: Direction vector representing a principal component

**Covariance Matrix**: Square matrix showing covariance between all pairs of features

**Explained Variance Ratio**: Percentage of total variance captured by selected components

**Word2Vec**: Neural network model that learns word embeddings from text

**Sentence Embedding**: Vector representation of a sentence derived from word embeddings

**Standardization**: Scaling features to have mean=0 and standard deviation=1

**Perplexity**: t-SNE parameter balancing local vs global structure preservation

---

## 14. References and Resources

### 14.1 Theoretical Background
- **PCA**: "Principal Component Analysis" - Pearson (1901)
- **t-SNE**: "Visualizing Data using t-SNE" - van der Maaten & Hinton (2008)
- **Word2Vec**: "Efficient Estimation of Word Representations" - Mikolov et al. (2013)

### 14.2 Implementation References
- NumPy documentation: https://numpy.org/doc/
- Gensim Word2Vec: https://radimrehurek.com/gensim/
- Matplotlib 3D plotting: https://matplotlib.org/stable/gallery/mplot3d/
- Scikit-learn t-SNE: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html

### 14.3 Related Work
- lesson16: Behavioral Text Clustering and Classification project

---

## 15. Approval and Sign-off

**Document Version**: 1.0
**Date**: 2025-11-10
**Status**: Draft - Ready for Implementation
**Author**: Claude AI Assistant
**Reviewer**: User

---

**Next Steps**:
1. Review and approve this PRD
2. Proceed to PLANNING.md creation
3. Begin implementation following approved specifications
