# Implementation Plan: Tropical Torelli Grid Classifier

## Overview

Build a supervised binary classification pipeline in `grid_classifier/` that distinguishes grid-like from non-grid street patterns using Tropical Torelli kernels (TTE/TTW). All new code lives in `grid_classifier/`; no existing files are modified. Imports shared utilities from `src/graph_utils.py`, `src/graph_dataset_preparation.py`, and `boston_example/utils/subgraph_sampling.py`.

## Tasks

- [x] 1. Set up project structure and shared imports
  - Create `grid_classifier/` directory with `__init__.py`, `generators/__init__.py`, `tests/__init__.py`, `data/`, `results/`
  - Create `grid_classifier/io_utils.py` with `graphs_to_json` and `graphs_from_json` functions for the project JSON format (`{"graphs": [{"name": ..., "nodes": [...], "edges": [[u,v,w],...]}]}`)
  - Verify imports from `src.graph_utils` (`compute_Q`, `ktte`, `kttw`, `pad_Q_matrices`), `src.graph_dataset_preparation` (`ensure_unique_edge_weights`), and `boston_example.utils.subgraph_sampling` (`extract_local_graph_by_radius`, `has_cycle`) work correctly via a sys.path setup in `__init__.py`
  - _Requirements: 11.1, 11.2, 11.3, 1.10, 2.9, 3.7_

- [-] 2. Implement grid graph generator
  - [ ] 2.1 Create `grid_classifier/generators/grid_generator.py` with `generate_grid_graphs` and internal helpers
    - Implement `_make_base_grid(rows, cols, rng)` with uneven row/col spacing
    - Implement `_perturb_positions(G, std, rng)` for Gaussian coordinate noise and edge weight recomputation
    - Implement `_remove_random_edges(G, prob, rng)` preserving connectivity and at least one cycle
    - Implement `_remove_block(G, rng)` for rectangular block removal preserving connectivity and cycle
    - Implement `_assign_random_weights(G, rng)` for random positive edge weights
    - Implement `generate_grid_graphs(n_graphs, min_dim, max_dim, edge_removal_prob, perturbation_std, block_removal_prob, seed)` that assembles the pipeline, verifies each graph is connected with ≥1 cycle, discards and regenerates failures, sets `graph["name"]`
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 1.11, 10.1_

  - [ ]* 2.2 Write property test: Generator output graphs are connected with at least one cycle (grid)
    - **Property 1: Generator output graphs are connected with at least one cycle**
    - Test `generate_grid_graphs` with varying batch sizes; verify `nx.is_connected(G)` and `has_cycle(G)` for each graph
    - **Validates: Requirements 1.2, 1.5, 1.7, 1.8**

  - [ ]* 2.3 Write property test: All generated grid graphs have positive edge weights
    - **Property 2: All generated graphs have positive edge weights**
    - Verify every edge weight > 0 for each graph in generated batches
    - **Validates: Requirements 1.6**

  - [ ]* 2.4 Write property test: Grid generator output count matches requested count
    - **Property 3: Generator output count matches requested count**
    - Call `generate_grid_graphs(n_graphs=n)` for varying n, verify `len(result) == n`
    - **Validates: Requirements 1.9**

  - [ ]* 2.5 Write property test: Grid graphs exhibit structural variation
    - **Property 15: Grid graphs exhibit structural variation**
    - Generate batches of ≥10 graphs, verify the set of `(num_nodes, num_edges)` pairs is not all identical
    - **Validates: Requirements 1.1, 1.3, 1.4, 10.1**


- [ ] 3. Implement non-grid graph generator
  - [ ] 3.1 Create `grid_classifier/generators/nongrid_generator.py` with `generate_nongrid_graphs` and internal topology helpers
    - Implement `_generate_radial(rng)` for hub-and-spoke with concentric rings
    - Implement `_generate_tree_with_loops(rng)` for random tree + added edges creating cycles
    - Implement `_generate_irregular_planar(rng)` for Delaunay triangulation on random points with edge removal
    - Implement `_generate_curvilinear(rng)` for smooth curved paths with cul-de-sac branches
    - Implement `generate_nongrid_graphs(n_graphs, seed)` that cycles through the 4 topology types, verifies connectivity + cycle, discards and regenerates failures, assigns random positive weights
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.10, 2.11_

  - [ ]* 3.2 Write property test: Non-grid generator output connected with cycle
    - **Property 1: Generator output graphs are connected with at least one cycle**
    - Test `generate_nongrid_graphs` with varying batch sizes; verify connectivity and cycle for each graph
    - **Validates: Requirements 2.5, 2.6**

  - [ ]* 3.3 Write property test: Non-grid graphs have positive edge weights
    - **Property 2: All generated graphs have positive edge weights**
    - Verify every edge weight > 0 for each non-grid graph
    - **Validates: Requirements 2.7**

  - [ ]* 3.4 Write property test: Non-grid generator output count matches requested
    - **Property 3: Generator output count matches requested count**
    - Call `generate_nongrid_graphs(n_graphs=n)` for varying n, verify `len(result) == n`
    - **Validates: Requirements 2.8**

  - [ ]* 3.5 Write property test: Non-grid topology types are balanced
    - **Property 14: Non-grid topology types are balanced**
    - Generate batches, count each topology type, verify each appears `n // 4` times (±1)
    - **Validates: Requirements 2.11**

- [ ] 4. Checkpoint - Verify generators
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 5. Implement JSON I/O round-trip and OSM extractor
  - [ ] 5.1 Finalize `grid_classifier/io_utils.py` with edge-case handling
    - Handle graphs with no edges, empty graph lists, and ensure node/edge ordering consistency
    - _Requirements: 1.10, 2.9, 3.7_

  - [ ]* 5.2 Write property test: JSON serialization round-trip
    - **Property 4: JSON serialization round-trip**
    - Generate random graphs (with names, integer nodes, weighted edges), serialize via `graphs_to_json`, deserialize via `graphs_from_json`, compare node sets, edge sets, and weights
    - **Validates: Requirements 1.10, 2.9, 3.7**

  - [ ] 5.3 Create `grid_classifier/osm_extractor.py` with `extract_osm_patches`
    - Accept list of city dicts with name/coords/label, use `extract_local_graph_by_radius` for radius-based extraction
    - Convert to undirected graphs with edge weights from "length" attribute
    - Discard tree subgraphs (no cycles), sample different center node on failure
    - Handle city download failures gracefully (log and skip)
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 10.3, 10.4_

  - [ ]* 5.4 Write property test: Seed determinism
    - **Property 5: Seed determinism**
    - Call generators twice with the same seed and parameters, verify identical output graphs
    - **Validates: Requirements 1.11, 2.10, 3.9, 8.6**


- [ ] 6. Implement Q matrix processing
  - [ ] 6.1 Create `grid_classifier/q_processing.py` with `compute_q_matrices`, `normalize_q`, and `normalize_q_matrices`
    - `compute_q_matrices(graphs, labels)` computes Q via `compute_Q`, discards 0×0 matrices (trees) and exceptions, returns filtered Q matrices, labels, and discard count
    - `normalize_q(Q, method)` supports "trace" and "frobenius" normalization; returns original Q unchanged when trace/norm is zero
    - `normalize_q_matrices(q_matrices, method)` applies normalization to a list
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 5.1, 5.2, 5.3, 5.4, 5.5, 10.2_

  - [ ]* 6.2 Write property test: Q matrix filtering removes all trees
    - **Property 6: Q matrix filtering removes all trees**
    - Create mixed datasets (trees + cyclic graphs), run `compute_q_matrices`, verify no 0×0 Q matrices remain
    - **Validates: Requirements 4.2, 10.2**

  - [ ]* 6.3 Write property test: Normalization produces unit scale
    - **Property 7: Normalization produces unit scale**
    - Generate random PSD matrices, normalize with "trace" → verify trace ≈ 1; normalize with "frobenius" → verify ‖Q‖_F ≈ 1
    - **Validates: Requirements 5.1, 5.2**

  - [ ]* 6.4 Write property test: Normalization preserves positive semi-definiteness
    - **Property 8: Normalization preserves positive semi-definiteness**
    - Generate random PSD matrices, normalize, verify all eigenvalues ≥ 0 (within tolerance)
    - **Validates: Requirements 5.5**

  - [ ]* 6.5 Write unit tests for Q processing edge cases
    - Test normalizing a zero matrix returns it unchanged (Req 5.3)
    - Test `compute_q_matrices` with a graph that raises an exception continues processing (Req 4.3)
    - Test discard counter is correct (Req 4.4)
    - _Requirements: 4.3, 4.4, 5.3_

- [ ] 7. Checkpoint - Verify Q processing
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 8. Implement kernel matrix computation
  - [ ] 8.1 Create `grid_classifier/kernel.py` with `compute_kernel_matrix` and `combine_multiscale_kernels`
    - `compute_kernel_matrix(q_matrices, kernel_fn, gamma)` computes symmetric pairwise kernel matrix using `ktte` or `kttw` with `pad_Q_matrices`; enforces `K[i,j] = K[j,i]`
    - `combine_multiscale_kernels(kernel_matrices, weights)` computes weighted sum of per-scale kernel matrices; defaults to equal weights
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6_

  - [ ]* 8.2 Write property test: Kernel matrix symmetry
    - **Property 9: Kernel matrix symmetry**
    - Generate lists of Q matrices, compute kernel matrix for both TTE and TTW, verify `K[i,j] == K[j,i]` for all i, j
    - **Validates: Requirements 6.1, 6.2, 6.4, 6.5**

  - [ ]* 8.3 Write property test: Multi-scale kernel combination is a weighted sum
    - **Property 10: Multi-scale kernel combination is a weighted sum**
    - Generate random kernel matrices and weights, verify `combine_multiscale_kernels` returns `sum(w_i * K_i)`
    - **Validates: Requirements 7.4**

  - [ ]* 8.4 Write unit test for multi-scale combiner edge cases
    - Test equal-weight default behavior
    - Test exclusion of graphs with no valid subgraph at a radius (Req 7.6)
    - _Requirements: 7.5, 7.6_


- [ ] 9. Implement SVM classifier and hyperparameter tuning
  - [ ] 9.1 Create `grid_classifier/classifier.py` with `train_evaluate_svm` and `hyperparameter_search`
    - `train_evaluate_svm(K, labels, test_size, C, seed)` performs stratified split, extracts `K_train` and `K_test` sub-matrices, trains `SVC(kernel="precomputed")`, returns metrics dict with accuracy, precision, recall, F1, train/test indices
    - `hyperparameter_search(q_matrices, labels, kernel_types, gamma_values, C_values, norm_methods, cv_folds, test_size, seed)` performs grid search with k-fold CV, returns best params, CV score, and test-set metrics after retraining
    - Raise `ValueError` on empty dataset after filtering
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7_

  - [ ]* 9.2 Write property test: Stratified split preserves class proportions
    - **Property 11: Stratified split preserves class proportions**
    - Generate binary label arrays, perform stratified split, verify class proportions in train and test sets are approximately equal to overall proportions
    - **Validates: Requirements 8.2**

  - [ ]* 9.3 Write property test: Kernel sub-matrix shapes are correct
    - **Property 12: Kernel sub-matrix shapes are correct**
    - Generate kernel matrix K of shape (N, N) and train/test split, verify `K_train` shape is `(n_train, n_train)` and `K_test` shape is `(n_test, n_train)`
    - **Validates: Requirements 8.3**

  - [ ]* 9.4 Write property test: Evaluation metrics are in valid range
    - **Property 13: Evaluation metrics are in valid range**
    - Run classifier on small synthetic data, verify accuracy, precision, recall, F1 are all in [0.0, 1.0]
    - **Validates: Requirements 8.5**

  - [ ]* 9.5 Write unit tests for classifier
    - Test label assignment (grid=1, non-grid=0) (Req 8.1)
    - Test hyperparameter search output contains `best_params` and `cv_score` (Req 9.6)
    - Test hyperparameter search explores both kernel types and both normalization methods (Req 9.1, 9.4)
    - _Requirements: 8.1, 9.1, 9.4, 9.6_

- [ ] 10. Checkpoint - Verify classifier and kernel
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 11. Wire pipeline orchestrator
  - [ ] 11.1 Create `grid_classifier/run_pipeline.py` as the main entry point
    - Generate or load grid + non-grid datasets via generators and `io_utils`
    - Optionally extract OSM patches via `osm_extractor`
    - Ensure unique edge weights via `ensure_unique_edge_weights`
    - Compute Q matrices, filter trees, normalize via `q_processing`
    - Compute kernel matrix via `kernel.compute_kernel_matrix`
    - Run `hyperparameter_search` from `classifier`
    - Print results report (accuracy, precision, recall, F1, best params)
    - Save datasets to `grid_classifier/data/` and results to `grid_classifier/results/`
    - _Requirements: 8.1, 10.5, 11.1, 11.4_

  - [ ]* 11.2 Write integration test: full pipeline on small synthetic dataset
    - Generate small batches (e.g., 10 grid + 10 non-grid), run through Q computation, kernel, and SVM training without errors
    - Verify output dict contains expected keys (accuracy, precision, recall, f1, best_params)
    - _Requirements: 8.5, 9.6_

- [ ] 12. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document (Properties 1–15)
- Unit tests validate specific examples and edge cases
- All code uses Python with `networkx`, `numpy`, `scipy`, `sklearn`, `hypothesis`, and `pytest`
- Imports from existing code use `sys.path` manipulation as specified in the design
