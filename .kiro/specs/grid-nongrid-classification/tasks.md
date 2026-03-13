# Implementation Plan: Grid vs Non-Grid Classification

## Overview

Implement binary classification between grid and non-grid graphs using tropical Torelli kernels and SVM. Create a non-grid graph generator script, then update the classification notebook to combine datasets, compute kernel matrices, train SVMs, and evaluate performance.

## Tasks

- [x] 1. Create the non-grid graph generator script
  - [x] 1.1 Implement `generate_nongrid_graph` and `graph_to_json` in `test_grid_no_grid/create_nongrid_jsons.py`
    - Implement `generate_nongrid_graph(num_nodes, model, rng)` supporting four models: Erdős-Rényi, Barabási-Albert, Watts-Strogatz, random tree
    - Erdős-Rényi: `p ≈ 2*(n-1) / (n*(n-1)/2)` with connectivity retry
    - Barabási-Albert: `m = max(1, int(sqrt(n)))`
    - Watts-Strogatz: `k = max(2, int(log2(n)))`, `p = 0.3`, with connectivity retry
    - Random tree: `nx.random_tree(n)` with random weights
    - Assign random positive edge weights via `rng.random()`
    - Discard and regenerate if graph is not connected
    - Reuse `graph_to_json(G, name)` pattern from `create_jsons.py` (ensure `u < v` ordering)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.7_

  - [x] 1.2 Implement `main()` with CLI, round-robin model selection, and JSON output
    - Accept `--seed` and `--num-graphs` CLI arguments via `argparse`
    - Default `num_graphs=1000`, seed is optional
    - Cycle through models round-robin: erdos_renyi, barabasi_albert, watts_strogatz, random_tree
    - Sample `num_nodes ~ Uniform(9, 64)` for each graph
    - Name each graph as `G{i}_{model}_{num_nodes}` (e.g., `G1_erdos_renyi_20`)
    - Save output to `test_grid_no_grid/synthetic_nongrid_graphs.json`
    - _Requirements: 1.6, 1.8, 1.9, 5.1_

  - [ ]* 1.3 Write property test: Generated non-grid graphs are valid (Property 1)
    - **Property 1: Generated non-grid graphs are valid**
    - Generate random parameters (num_nodes in [9,64], model choice), produce a graph, assert connected + undirected + positive weights
    - **Validates: Requirements 1.1, 1.3, 1.4**

  - [ ]* 1.4 Write property test: Node counts are in range (Property 2)
    - **Property 2: Generated non-grid graph node counts are in range**
    - Generate random num_nodes in [9,64], produce graph, assert node count matches
    - **Validates: Requirements 1.2**

  - [ ]* 1.5 Write property test: Generator produces requested count (Property 3)
    - **Property 3: Generator produces requested count**
    - Generate random N in [1,50], run generator, assert output length == N
    - **Validates: Requirements 1.6**

  - [ ]* 1.6 Write property test: Output JSON schema and naming convention (Property 4)
    - **Property 4: Output JSON schema and naming convention**
    - Generate graphs, serialize to JSON, validate schema fields (`name`, `nodes`, `edges` with `u < v`) and name prefix contains model name
    - **Validates: Requirements 1.7, 1.9**

  - [ ]* 1.7 Write property test: Seed determinism (Property 9)
    - **Property 9: Seed determinism for generator**
    - Generate a random seed, run generator twice with same seed and params, assert outputs are identical
    - **Validates: Requirements 5.1**

- [ ] 2. Checkpoint - Verify non-grid generator
  - Ensure all tests pass, ask the user if questions arise.

- [x] 3. Update the classification notebook with combined dataset and kernel computation
  - [x] 3.1 Add cells to load non-grid graphs, combine datasets, and assign labels
    - Load non-grid graphs from `synthetic_nongrid_graphs.json` using existing `load_graphs_from_json`
    - Apply `ensure_unique_edge_weights` to non-grid graphs
    - Concatenate grid + non-grid graphs into `all_graphs`
    - Create label array: `+1` for grid, `-1` for non-grid
    - _Requirements: 2.1, 2.2, 2.3, 2.4_

  - [x] 3.2 Add cell to compute Q matrices with error handling
    - Iterate over `all_graphs`, call `compute_Q` for each
    - Wrap in try/except to skip graphs where `compute_Q` fails
    - Track valid indices and filter the label array accordingly
    - _Requirements: 3.1, 3.4_

  - [x] 3.3 Add cells to build ktte and kttw kernel matrices
    - Implement `build_kernel_matrix(Q_list, kernel_fn, gamma)` helper
    - Pad Q matrices using `pad_Q_matrices` before computing kernel values
    - Build full symmetric kernel matrices for both `ktte` and `kttw`
    - _Requirements: 3.2, 3.3_

  - [ ]* 3.4 Write property test: Correct labeling of combined dataset (Property 5)
    - **Property 5: Correct labeling of combined dataset**
    - Generate random m, n > 0, create dummy graph lists, combine and label, assert label array correctness
    - **Validates: Requirements 2.2, 2.3**

  - [ ]* 3.5 Write property test: Kernel matrices are symmetric with unit diagonal (Property 6)
    - **Property 6: Kernel matrices are symmetric with unit diagonal**
    - Generate random small Q matrices, build kernel matrix, assert symmetry and diagonal ≈ 1.0
    - **Validates: Requirements 3.2, 3.3**

  - [ ]* 3.6 Write property test: Failed Q computations are excluded consistently (Property 7)
    - **Property 7: Failed Q computations are excluded consistently**
    - Generate a mixed list of valid and invalid graphs, run Q computation with error handling, assert Q list and filtered labels have same length
    - **Validates: Requirements 3.4**

- [ ] 4. Checkpoint - Verify dataset loading and kernel computation
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Add SVM training, evaluation, and results comparison to the notebook
  - [x] 5.1 Add cells for stratified train/test split and SVM evaluation
    - Perform stratified 80/20 split with `random_state=42`
    - Implement `evaluate_kernel(K, labels, idx_train, idx_test, kernel_name)` helper
    - Train `SVC(kernel='precomputed')` on training kernel submatrix
    - Predict on test kernel submatrix
    - Report accuracy, precision, recall, F1-score for both ktte and kttw kernels
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 5.2_

  - [x] 5.2 Add summary cell comparing ktte vs kttw classification performance
    - Display a side-by-side comparison table of metrics for both kernels
    - _Requirements: 4.5_

  - [ ]* 5.3 Write property test: Stratified split preserves class proportions (Property 8)
    - **Property 8: Stratified split preserves class proportions**
    - Generate random binary label arrays, perform stratified split, assert class ratios preserved within tolerance
    - **Validates: Requirements 4.1**

- [ ] 6. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Property tests validate universal correctness properties from the design document
- All property-based tests use `hypothesis` with a minimum of 100 iterations
- The notebook is a `.ipynb` file; implementation tasks add/modify cells rather than standalone `.py` modules
