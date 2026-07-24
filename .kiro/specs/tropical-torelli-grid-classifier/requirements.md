# Requirements Document

## Introduction

This feature builds a supervised binary classification pipeline that distinguishes grid-like from non-grid street patterns using Tropical Torelli kernels (TTE and TTW). It replaces the existing OneClassSVM approach with a two-class `SVC(kernel="precomputed")` trained on kernel matrices derived from Q matrices. The pipeline includes realistic dataset generation (imperfect grids with variations, diverse non-grid topologies, real OSM patches), radius-based subgraph extraction that preserves cycles, Q matrix normalization, multi-scale kernel combination, and hyperparameter tuning via cross-validation. All new code resides in a dedicated folder; no existing files are modified.

## Glossary

- **Pipeline**: The new supervised binary classification system contained in a dedicated folder.
- **Q_Matrix**: The tropical Torelli matrix computed by `compute_Q(G)` for a connected weighted graph. A PSD matrix of shape (g, g) where g = edges − nodes + 1 is the graph genus. Returns a 0×0 array for trees.
- **TTE_Kernel**: Tropical Torelli–Euclidean kernel: `k_TTE(G_i, G_j) = exp(−gamma * ||Q_i − Q_j||_F²)`.
- **TTW_Kernel**: Tropical Torelli–Wasserstein kernel using Bures–Wasserstein distance: `k_TTW(G_i, G_j) = exp(−gamma * BW²(Q_i, Q_j))`.
- **Kernel_Matrix**: A symmetric matrix K where `K[i,j]` is the kernel value between graphs i and j, used as a precomputed kernel for SVM.
- **SVM_Classifier**: `sklearn.svm.SVC(kernel="precomputed")` trained with binary labels (1 = grid, 0 = non-grid).
- **Grid_Generator**: Module that produces varied grid-like graphs (imperfect grids with edge removal, coordinate perturbation, uneven spacing, missing blocks) while preserving cycles.
- **NonGrid_Generator**: Module that produces structurally non-grid graphs (radial/hub-and-spoke, tree-like with few loops, irregular planar, curvilinear suburban layouts).
- **OSM_Extractor**: Module that extracts real street network patches from OpenStreetMap using radius-based sampling.
- **Q_Normalizer**: Component that normalizes Q matrices to remove scale effects (trace normalization or Frobenius normalization).
- **Multi_Scale_Combiner**: Component that computes kernels at multiple radii and combines them into a single kernel matrix.
- **Hyperparameter_Tuner**: Component that performs grid search with cross-validation over kernel type, gamma, C, and normalization method.

## Requirements

### Requirement 1: Varied Grid Graph Generation (Positive Class)

**User Story:** As a researcher, I want to generate realistic grid-like graphs with imperfections, so that the classifier learns to recognize grid patterns beyond perfect lattices.

#### Acceptance Criteria

1. THE Grid_Generator SHALL produce grid graphs with random dimensions where rows and columns are each sampled independently from the range [4, 12].
2. WHEN generating a grid graph, THE Grid_Generator SHALL randomly remove edges with a configurable probability while preserving graph connectivity and at least one cycle.
3. WHEN generating a grid graph, THE Grid_Generator SHALL apply slight coordinate perturbation by adding Gaussian noise to node positions.
4. WHEN generating a grid graph, THE Grid_Generator SHALL apply uneven spacing by sampling row and column spacings from a non-uniform distribution.
5. WHEN generating a grid graph, THE Grid_Generator SHALL occasionally remove rectangular blocks of nodes (simulating missing city blocks) while preserving connectivity and at least one cycle.
6. THE Grid_Generator SHALL assign random positive edge weights to each generated graph.
7. THE Grid_Generator SHALL verify that each generated graph is connected and contains at least one cycle before including the graph in the output.
8. IF a generated graph is a tree (genus 0) or is disconnected, THEN THE Grid_Generator SHALL discard the graph and regenerate a replacement.
9. THE Grid_Generator SHALL produce a configurable number of graphs (default 500).
10. THE Grid_Generator SHALL output graphs in the project JSON format: `{"graphs": [{"name": "...", "nodes": [...], "edges": [[u, v, weight], ...]}]}`.
11. THE Grid_Generator SHALL accept an optional random seed parameter to produce deterministic output.

### Requirement 2: Non-Grid Graph Generation (Negative Class)

**User Story:** As a researcher, I want to generate diverse non-grid graph topologies, so that the negative class covers the range of real-world non-grid street patterns.

#### Acceptance Criteria

1. THE NonGrid_Generator SHALL produce radial (hub-and-spoke) graphs where a central node connects to peripheral nodes arranged in concentric rings.
2. THE NonGrid_Generator SHALL produce tree-like graphs with a small number of added loops (ensuring at least one cycle exists).
3. THE NonGrid_Generator SHALL produce irregular planar graphs using Delaunay triangulation on random point sets with random edge removal.
4. THE NonGrid_Generator SHALL produce curvilinear suburban-style layouts by generating smooth curved paths with cul-de-sac branches.
5. THE NonGrid_Generator SHALL verify that each generated graph is connected and contains at least one cycle before including the graph in the output.
6. IF a generated graph is a tree (genus 0) or is disconnected, THEN THE NonGrid_Generator SHALL discard the graph and regenerate a replacement.
7. THE NonGrid_Generator SHALL assign random positive edge weights to each generated graph.
8. THE NonGrid_Generator SHALL produce a configurable number of graphs (default 500).
9. THE NonGrid_Generator SHALL output graphs in the same JSON format as the Grid_Generator.
10. THE NonGrid_Generator SHALL accept an optional random seed parameter to produce deterministic output.
11. THE NonGrid_Generator SHALL cycle through the four topology types (radial, tree-with-loops, irregular planar, curvilinear) to ensure balanced representation.

### Requirement 3: Real OSM Street Patch Extraction

**User Story:** As a researcher, I want to extract real street network patches from OpenStreetMap for both grid and non-grid cities, so that the classifier is validated on real-world data.

#### Acceptance Criteria

1. THE OSM_Extractor SHALL accept a list of city names or coordinates and a street network type parameter.
2. WHEN extracting a subgraph, THE OSM_Extractor SHALL choose a center node and extract all nodes within a fixed radius measured in meters using shortest-path distance (not BFS with node limit).
3. THE OSM_Extractor SHALL keep the full induced subgraph of all nodes within the radius.
4. WHEN a subgraph is extracted, THE OSM_Extractor SHALL verify that the subgraph contains at least one cycle (number_of_cycles > 0).
5. IF an extracted subgraph is a tree or contains no cycles, THEN THE OSM_Extractor SHALL discard the subgraph and sample a different center node.
6. THE OSM_Extractor SHALL convert extracted subgraphs to undirected graphs with edge weights derived from the "length" attribute.
7. THE OSM_Extractor SHALL output extracted patches in the same JSON format as the synthetic generators.
8. THE OSM_Extractor SHALL accept a configurable number of patches to extract per city and a configurable extraction radius.
9. THE OSM_Extractor SHALL accept an optional random seed parameter to produce deterministic center-node selection.

### Requirement 4: Q Matrix Computation and Filtering

**User Story:** As a researcher, I want to compute Q matrices for all graphs and discard any graph whose Q matrix is empty, so that only graphs with non-trivial topology enter the kernel computation.

#### Acceptance Criteria

1. THE Pipeline SHALL compute the Q_Matrix for each graph in the dataset using `compute_Q`.
2. WHEN `compute_Q` returns a 0×0 matrix (the graph is a tree), THE Pipeline SHALL discard that graph and its label from the dataset.
3. IF `compute_Q` raises an exception for a graph, THEN THE Pipeline SHALL log a warning, discard that graph and its label, and continue processing.
4. THE Pipeline SHALL report the number of graphs discarded due to empty Q matrices or computation errors.

### Requirement 5: Q Matrix Normalization

**User Story:** As a researcher, I want to normalize Q matrices to remove scale effects, so that kernel values are comparable across graphs of different sizes.

#### Acceptance Criteria

1. THE Q_Normalizer SHALL support trace normalization: `Q_normalized = Q / trace(Q)`.
2. THE Q_Normalizer SHALL support Frobenius normalization: `Q_normalized = Q / ||Q||_F`.
3. WHEN trace(Q) is zero or ||Q||_F is zero, THE Q_Normalizer SHALL return the original Q matrix unchanged.
4. THE Q_Normalizer SHALL accept a parameter selecting which normalization method to apply.
5. THE Q_Normalizer SHALL preserve the positive semi-definiteness of the Q matrix after normalization.

### Requirement 6: Kernel Matrix Computation

**User Story:** As a researcher, I want to compute pairwise kernel matrices using both TTE and TTW kernels, so that I can compare their classification performance.

#### Acceptance Criteria

1. THE Pipeline SHALL compute a symmetric Kernel_Matrix using the TTE_Kernel function (`ktte`) over all pairs of (normalized) Q matrices.
2. THE Pipeline SHALL compute a symmetric Kernel_Matrix using the TTW_Kernel function (`kttw`) over all pairs of (normalized) Q matrices.
3. THE Pipeline SHALL accept a gamma parameter for each kernel computation.
4. THE Pipeline SHALL use `pad_Q_matrices` to handle Q matrices of different sizes before computing each kernel value.
5. WHEN computing the Kernel_Matrix, THE Pipeline SHALL enforce symmetry by setting `K[i,j] = K[j,i]` for each computed pair.

### Requirement 7: Multi-Scale Kernel Combination

**User Story:** As a researcher, I want to compute kernels at multiple spatial scales and combine them, so that the classifier captures both local and global street pattern structure.

#### Acceptance Criteria

1. THE Multi_Scale_Combiner SHALL accept a list of radii (small, medium, large) for subgraph extraction.
2. WHEN processing a graph from OSM data, THE Multi_Scale_Combiner SHALL extract subgraphs at each specified radius from the same center node.
3. THE Multi_Scale_Combiner SHALL compute a separate Kernel_Matrix (K_1, K_2, K_3) for each radius scale.
4. THE Multi_Scale_Combiner SHALL combine the per-scale kernel matrices into a single matrix using a weighted sum: `K = a*K_1 + b*K_2 + c*K_3`.
5. THE Multi_Scale_Combiner SHALL accept configurable combination weights (default: equal weights a = b = c = 1/3).
6. IF a graph has no valid subgraph at a particular radius (e.g., the subgraph is a tree), THEN THE Multi_Scale_Combiner SHALL exclude that graph from the combined kernel matrix.

### Requirement 8: SVM Training and Evaluation

**User Story:** As a researcher, I want to train a supervised SVM on the precomputed kernel and evaluate classification performance, so that I can validate the Tropical Torelli kernel approach.

#### Acceptance Criteria

1. THE Pipeline SHALL assign label 1 to grid graphs and label 0 to non-grid graphs.
2. THE Pipeline SHALL split the dataset into training and test sets using a stratified split (default 80/20).
3. THE Pipeline SHALL extract the training kernel sub-matrix `K_train = K[train_idx, train_idx]` and the test kernel sub-matrix `K_test = K[test_idx, train_idx]`.
4. THE Pipeline SHALL train an SVM_Classifier using `sklearn.svm.SVC(kernel="precomputed")` on K_train with the training labels.
5. THE Pipeline SHALL predict labels on K_test and report accuracy, precision, recall, and F1-score.
6. THE Pipeline SHALL set a fixed random seed for the train/test split to ensure reproducibility.

### Requirement 9: Hyperparameter Tuning

**User Story:** As a researcher, I want to perform grid search with cross-validation over key hyperparameters, so that I can find the optimal configuration for classification.

#### Acceptance Criteria

1. THE Hyperparameter_Tuner SHALL search over kernel type: TTE_Kernel and TTW_Kernel.
2. THE Hyperparameter_Tuner SHALL search over a configurable range of gamma values for the kernel.
3. THE Hyperparameter_Tuner SHALL search over a configurable range of C values for the SVM_Classifier.
4. THE Hyperparameter_Tuner SHALL search over normalization type: trace normalization and Frobenius normalization.
5. THE Hyperparameter_Tuner SHALL use k-fold cross-validation (default k=5) on the training set to evaluate each hyperparameter combination.
6. THE Hyperparameter_Tuner SHALL report the best hyperparameter combination and its cross-validation score.
7. THE Hyperparameter_Tuner SHALL retrain the SVM_Classifier with the best hyperparameters on the full training set and evaluate on the held-out test set.

### Requirement 10: Pitfall Avoidance Constraints

**User Story:** As a researcher, I want the pipeline to enforce constraints that avoid known pitfalls, so that the classifier generalizes to real-world street patterns.

#### Acceptance Criteria

1. THE Grid_Generator SHALL produce imperfect grids with variations (edge removal, perturbation, missing blocks) and SHALL NOT produce only perfect lattice grids.
2. THE Pipeline SHALL discard any graph whose Q_Matrix is 0×0 (trees) and SHALL NOT include trees in the kernel computation.
3. THE OSM_Extractor SHALL use radius-based extraction (meters) and SHALL NOT use BFS with a node-count limit for subgraph extraction.
4. THE OSM_Extractor SHALL verify cycle presence after extraction and SHALL NOT include subgraphs where all cycles have been removed by the extraction boundary.
5. THE Pipeline SHALL include both synthetic and real OSM graphs in the training data and SHALL NOT train exclusively on synthetic grids.

### Requirement 11: Output and File Organization

**User Story:** As a researcher, I want all new code in a dedicated folder with no modifications to existing files, so that the existing codebase remains untouched.

#### Acceptance Criteria

1. THE Pipeline SHALL place all new source code, scripts, and notebooks in a single new dedicated folder.
2. THE Pipeline SHALL NOT modify any existing files in the repository.
3. THE Pipeline SHALL import shared utilities (`compute_Q`, `ktte`, `kttw`, `pad_Q_matrices`, `ensure_unique_edge_weights`, `extract_local_graph_by_radius`, `has_cycle`) from their existing locations via relative or absolute imports.
4. THE Pipeline SHALL save generated datasets, trained models, and evaluation results within the dedicated folder or its subdirectories.
