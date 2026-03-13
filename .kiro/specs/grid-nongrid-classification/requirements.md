# Requirements Document

## Introduction

This feature extends the `test_grid_no_grid` experiment to perform binary classification between grid-like and non-grid-like graphs using tropical Torelli kernels and SVM. A new script generates non-grid-like graphs of comparable size to the existing synthetic grids. The main notebook is updated to combine both classes, compute kernel matrices over the full dataset, train an SVM classifier with labels (+1 grid, -1 non-grid), and evaluate classification performance.

## Glossary

- **Grid_Generator**: The existing `create_jsons.py` script that produces synthetic grid-structured graphs.
- **NonGrid_Generator**: A new Python script (`create_nongrid_jsons.py`) that produces synthetic non-grid-like graphs.
- **Graph**: A connected, undirected, weighted NetworkX graph.
- **Q_Matrix**: The tropical Torelli matrix computed by `compute_Q` for a connected weighted graph.
- **Kernel_Matrix**: A symmetric positive semi-definite matrix of pairwise kernel values (ktte or kttw) over a set of graphs.
- **SVM_Classifier**: A support vector machine trained on a precomputed kernel matrix with binary labels.
- **Classification_Notebook**: The updated `test_grids.ipynb` Jupyter notebook that orchestrates loading, kernel computation, training, and evaluation.

## Requirements

### Requirement 1: Non-Grid Graph Generation

**User Story:** As a researcher, I want to generate synthetic non-grid-like graphs of similar sizes to the grid graphs, so that I have a negative class for binary classification.

#### Acceptance Criteria

1. THE NonGrid_Generator SHALL produce connected, undirected, weighted graphs using NetworkX random graph models that are structurally distinct from grid graphs (e.g., Erdős-Rényi, Barabási-Albert, Watts-Strogatz, or random tree-based models).
2. WHEN generating a non-grid graph, THE NonGrid_Generator SHALL sample the number of nodes uniformly from the range 9 to 64 (matching the grid size range of 3×3 to 8×8).
3. THE NonGrid_Generator SHALL assign random positive edge weights to each generated graph.
4. THE NonGrid_Generator SHALL verify that each generated graph is connected before including the graph in the output.
5. IF a generated graph is not connected, THEN THE NonGrid_Generator SHALL discard the graph and regenerate a replacement.
6. THE NonGrid_Generator SHALL produce a configurable number of graphs (default 1000, matching the Grid_Generator).
7. THE NonGrid_Generator SHALL output graphs in the same JSON format as the Grid_Generator: `{"graphs": [{"name": "...", "nodes": [...], "edges": [[u, v, weight], ...]}, ...]}`.
8. THE NonGrid_Generator SHALL save the output to a file named `synthetic_nongrid_graphs.json` in the `test_grid_no_grid` directory.
9. THE NonGrid_Generator SHALL name each graph with a prefix indicating the graph model used (e.g., `G1_erdos_renyi_20`, `G2_barabasi_albert_15`).

### Requirement 2: Combined Dataset Loading

**User Story:** As a researcher, I want to load both grid and non-grid graph datasets in the notebook, so that I can build a combined dataset with class labels.

#### Acceptance Criteria

1. THE Classification_Notebook SHALL load grid graphs from `synthetic_grid_graphs.json` and non-grid graphs from `synthetic_nongrid_graphs.json`.
2. THE Classification_Notebook SHALL assign label +1 to each grid graph and label -1 to each non-grid graph.
3. THE Classification_Notebook SHALL concatenate both sets into a single list of graphs with a corresponding label array.
4. THE Classification_Notebook SHALL apply `ensure_unique_edge_weights` to each graph before computing Q matrices.

### Requirement 3: Kernel Matrix Computation Over Combined Dataset

**User Story:** As a researcher, I want to compute kernel matrices over the combined grid and non-grid dataset, so that I can use the kernel for SVM classification.

#### Acceptance Criteria

1. THE Classification_Notebook SHALL compute the Q_Matrix for each graph in the combined dataset using `compute_Q`.
2. THE Classification_Notebook SHALL compute a full symmetric Kernel_Matrix using the `ktte` kernel function over all pairs of Q matrices.
3. THE Classification_Notebook SHALL compute a full symmetric Kernel_Matrix using the `kttw` kernel function over all pairs of Q matrices.
4. IF `compute_Q` fails for a graph (e.g., the graph is disconnected or degenerate), THEN THE Classification_Notebook SHALL skip that graph and remove the corresponding label from the label array.

### Requirement 4: SVM Training and Evaluation

**User Story:** As a researcher, I want to train an SVM on the precomputed kernel and evaluate classification accuracy, so that I can validate whether the tropical Torelli kernel discriminates grid from non-grid structures.

#### Acceptance Criteria

1. THE Classification_Notebook SHALL split the dataset into training and test sets using a stratified split (e.g., 80/20).
2. THE Classification_Notebook SHALL train an SVM_Classifier using `sklearn.svm.SVC` with `kernel='precomputed'` on the training portion of the Kernel_Matrix.
3. THE Classification_Notebook SHALL evaluate the SVM_Classifier on the test portion and report accuracy, precision, recall, and F1-score.
4. THE Classification_Notebook SHALL perform the training and evaluation for both the ktte-based and kttw-based Kernel_Matrices.
5. THE Classification_Notebook SHALL display a summary comparing classification performance between the two kernels.

### Requirement 5: Reproducibility

**User Story:** As a researcher, I want the experiment to be reproducible, so that I can replicate results across runs.

#### Acceptance Criteria

1. THE NonGrid_Generator SHALL accept an optional random seed parameter to produce deterministic output.
2. THE Classification_Notebook SHALL set a fixed random seed for the train/test split.
