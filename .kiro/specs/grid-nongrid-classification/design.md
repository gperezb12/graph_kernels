# Design Document: Grid vs Non-Grid Classification

## Overview

This feature adds binary classification capability to the `test_grid_no_grid` experiment. It introduces a non-grid graph generator (`create_nongrid_jsons.py`) that produces synthetic graphs structurally distinct from grids, and updates the existing notebook to combine both classes, compute tropical Torelli kernel matrices (ktte and kttw), train SVM classifiers on precomputed kernels, and compare classification performance.

The pipeline is:
1. Generate non-grid graphs (Erdős-Rényi, Barabási-Albert, Watts-Strogatz, random trees) matching grid node counts (9–64)
2. Load both datasets, assign labels (+1 grid, -1 non-grid)
3. Compute Q matrices via `compute_Q`, then full kernel matrices via `ktte` and `kttw`
4. Train/evaluate SVM with `kernel='precomputed'` using stratified 80/20 split
5. Report accuracy, precision, recall, F1 for both kernels

## Architecture

```mermaid
flowchart TD
    A[create_jsons.py] -->|synthetic_grid_graphs.json| D[Classification Notebook]
    B[create_nongrid_jsons.py] -->|synthetic_nongrid_graphs.json| D
    C[src/graph_utils.py] --> D
    E[src/graph_dataset_preparation.py] --> D

    subgraph Classification Notebook
        D1[Load both JSON files] --> D2[Assign labels +1/-1]
        D2 --> D3[ensure_unique_edge_weights]
        D3 --> D4[compute_Q for each graph]
        D4 --> D5[Build ktte kernel matrix]
        D4 --> D6[Build kttw kernel matrix]
        D5 --> D7[SVM train/eval ktte]
        D6 --> D8[SVM train/eval kttw]
        D7 --> D9[Compare results]
        D8 --> D9
    end
```

### Component Responsibilities

- `create_nongrid_jsons.py`: Standalone script generating non-grid graphs. Mirrors `create_jsons.py` in structure and output format.
- `test_grids.ipynb` (updated): Orchestrates the full classification pipeline. No new Python modules are introduced; all logic lives in notebook cells using existing `src/` utilities.
- `src/graph_utils.py`: Unchanged. Provides `compute_Q`, `ktte`, `kttw`, `pad_Q_matrices`.
- `src/graph_dataset_preparation.py`: Unchanged. Provides `ensure_unique_edge_weights`.

## Components and Interfaces

### 1. Non-Grid Graph Generator (`test_grid_no_grid/create_nongrid_jsons.py`)

**Interface:**
```python
# CLI: python create_nongrid_jsons.py [--seed SEED] [--num-graphs N]

def generate_nongrid_graph(num_nodes: int, model: str, rng: random.Random) -> nx.Graph:
    """Generate a single connected non-grid graph.
    
    Args:
        num_nodes: Target node count (9–64).
        model: One of 'erdos_renyi', 'barabasi_albert', 'watts_strogatz', 'random_tree'.
        rng: Random number generator for reproducibility.
    
    Returns:
        Connected, undirected, weighted nx.Graph.
    """

def graph_to_json(G: nx.Graph, name: str) -> dict:
    """Convert graph to JSON-serializable dict. Same format as create_jsons.py."""

def main(num_graphs: int = 1000, seed: int | None = None) -> None:
    """Generate num_graphs non-grid graphs and save to synthetic_nongrid_graphs.json."""
```

**Graph model selection strategy:**
- Cycle through models uniformly (round-robin) to ensure balanced representation
- For each graph, sample `num_nodes ~ Uniform(9, 64)`
- Model-specific parameters:
  - Erdős-Rényi: `p` chosen to target ~2× tree edges (p ≈ 2*(n-1) / (n*(n-1)/2)) to get moderate density, with connectivity retry
  - Barabási-Albert: `m = max(1, int(sqrt(n)))` attachment edges
  - Watts-Strogatz: `k = max(2, int(log2(n)))` nearest neighbors, `p = 0.3` rewiring
  - Random tree: `nx.random_tree(n)` with random weights (produces trees, genus 0, so Q is trivial — include for diversity but these will have empty Q matrices)

**Connectivity guarantee:** If a generated graph is disconnected, discard and regenerate (retry loop).

**Edge weights:** Each edge gets `weight = rng.random()` (Uniform(0,1)).

**Output:** `test_grid_no_grid/synthetic_nongrid_graphs.json` in identical format to `synthetic_grid_graphs.json`.

### 2. Updated Classification Notebook (`test_grid_no_grid/test_grids.ipynb`)

The notebook adds cells after the existing grid-loading code:

**Cell: Load non-grid graphs**
```python
nongrid_path = project_root / "test_grid_no_grid" / "synthetic_nongrid_graphs.json"
nongrid_loaded = load_graphs_from_json(nongrid_path)
nongrid_graphs = ensure_unique_edge_weights(nongrid_loaded, epsilon=1e-8)
```

**Cell: Combine and label**
```python
all_graphs = grid_graphs + nongrid_graphs
labels = np.array([+1]*len(grid_graphs) + [-1]*len(nongrid_graphs))
```

**Cell: Compute Q matrices (with error handling)**
```python
Q_matrices = []
valid_indices = []
for i, G in enumerate(all_graphs):
    try:
        Q = compute_Q(G)
        Q_matrices.append(Q)
        valid_indices.append(i)
    except (ValueError, Exception):
        continue  # skip disconnected/degenerate graphs
labels = labels[valid_indices]
```

**Cell: Build kernel matrices**
```python
def build_kernel_matrix(Q_list, kernel_fn, gamma=1.0):
    n = len(Q_list)
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            val = kernel_fn(Q_list[i], Q_list[j], gamma)
            K[i, j] = K[j, i] = val
    return K

K_tte = build_kernel_matrix(Q_matrices, ktte)
K_ttw = build_kernel_matrix(Q_matrices, kttw)
```

**Cell: SVM training and evaluation**
```python
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

SEED = 42
idx_train, idx_test = train_test_split(
    range(len(labels)), test_size=0.2, stratify=labels, random_state=SEED
)

def evaluate_kernel(K, labels, idx_train, idx_test, kernel_name):
    K_train = K[np.ix_(idx_train, idx_train)]
    K_test = K[np.ix_(idx_test, idx_train)]
    y_train, y_test = labels[idx_train], labels[idx_test]
    
    svm = SVC(kernel='precomputed')
    svm.fit(K_train, y_train)
    y_pred = svm.predict(K_test)
    
    return {
        'kernel': kernel_name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
    }
```

## Data Models

### Graph JSON Format (shared by both generators)

```json
{
  "graphs": [
    {
      "name": "G1_erdos_renyi_20",
      "nodes": [1, 2, 3, ...],
      "edges": [[1, 2, 0.4532], [1, 3, 0.7821], ...]
    }
  ]
}
```

- `name`: String. Grid graphs use `G{i}_grid_{rows}x{cols}`. Non-grid graphs use `G{i}_{model}_{num_nodes}`.
- `nodes`: List of integer node IDs.
- `edges`: List of `[u, v, weight]` triples. `u < v` enforced. `weight` is a positive float.

### In-Memory Data Structures

| Structure | Type | Description |
|-----------|------|-------------|
| `all_graphs` | `list[nx.Graph]` | Combined grid + non-grid graphs |
| `labels` | `np.ndarray` (int) | +1 for grid, -1 for non-grid |
| `Q_matrices` | `list[np.ndarray]` | Tropical Torelli matrices, variable size |
| `K_tte` | `np.ndarray` (n×n) | ktte kernel matrix over valid graphs |
| `K_ttw` | `np.ndarray` (n×n) | kttw kernel matrix over valid graphs |
| `idx_train` | `list[int]` | Training indices (80%) |
| `idx_test` | `list[int]` | Test indices (20%) |

### SVM Configuration

- `sklearn.svm.SVC(kernel='precomputed')`
- Default `C=1.0` (can be tuned later)
- Stratified train/test split with `random_state=42`



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Generated non-grid graphs are valid

*For any* graph produced by the NonGrid_Generator, it must be connected, undirected, and every edge must have a positive float weight.

**Validates: Requirements 1.1, 1.3, 1.4**

### Property 2: Generated non-grid graph node counts are in range

*For any* graph produced by the NonGrid_Generator, the number of nodes must be in the range [9, 64].

**Validates: Requirements 1.2**

### Property 3: Generator produces requested count

*For any* requested count N passed to the NonGrid_Generator, the output must contain exactly N graphs.

**Validates: Requirements 1.6**

### Property 4: Output JSON schema and naming convention

*For any* graph entry in the NonGrid_Generator output, it must have fields `name` (string containing the model name), `nodes` (list of ints), and `edges` (list of `[u, v, weight]` triples with `u < v`), and the `name` must contain a prefix indicating the graph model used.

**Validates: Requirements 1.7, 1.9**

### Property 5: Correct labeling of combined dataset

*For any* two lists of grid graphs (size m) and non-grid graphs (size n), combining them and assigning labels must produce a label array of length m+n where the first m entries are +1 and the remaining n entries are -1.

**Validates: Requirements 2.2, 2.3**

### Property 6: Kernel matrices are symmetric with unit diagonal

*For any* list of Q matrices and either kernel function (ktte or kttw), the resulting kernel matrix must be symmetric and have all diagonal entries equal to 1.0 (within floating-point tolerance).

**Validates: Requirements 3.2, 3.3**

### Property 7: Failed Q computations are excluded consistently

*For any* combined dataset where some graphs cause `compute_Q` to raise an exception, the resulting list of Q matrices and the filtered label array must have the same length, and that length must be less than or equal to the original dataset size.

**Validates: Requirements 3.4**

### Property 8: Stratified split preserves class proportions

*For any* label array and stratified 80/20 split, the class ratio in the training set and the class ratio in the test set must each be within a tolerance of the overall class ratio.

**Validates: Requirements 4.1**

### Property 9: Seed determinism for generator

*For any* seed value, running the NonGrid_Generator twice with the same seed and parameters must produce identical output (same graph names, same node lists, same edge lists with same weights).

**Validates: Requirements 5.1**

## Error Handling

| Scenario | Handling |
|----------|----------|
| Non-grid graph generation produces disconnected graph | Discard and retry (bounded retry loop with max attempts to avoid infinite loops) |
| `compute_Q` raises `ValueError` (disconnected/degenerate graph) | Skip graph, remove corresponding label, log warning |
| JSON file not found | Raise `FileNotFoundError` with descriptive message |
| Empty Q matrix (tree graph, genus 0) | Include in dataset — `pad_Q_matrices` handles size mismatch via zero-padding |
| Kernel matrix contains NaN (numerical issues in `sqrtm`) | Log warning; consider falling back to ktte which is numerically stable |
| All graphs of one class fail Q computation | Raise error before SVM training (stratified split would fail) |

## Testing Strategy

### Unit Tests

Focus on specific examples and edge cases:

- Generator produces a valid graph for each model type (Erdős-Rényi, Barabási-Albert, Watts-Strogatz, random tree)
- `load_graphs_from_json` correctly parses the non-grid JSON format
- `build_kernel_matrix` returns correct values for a small hand-crafted example (e.g., 3 graphs)
- `evaluate_kernel` returns a dict with all expected metric keys
- Edge case: all graphs are trees (genus 0, empty Q) — kernel matrix should still be computable
- Edge case: single graph per class — SVM should still train (though results are meaningless)

### Property-Based Tests

Use `hypothesis` as the property-based testing library. Each test runs a minimum of 100 iterations.

- **Feature: grid-nongrid-classification, Property 1: Generated non-grid graphs are valid** — Generate random parameters (num_nodes in [9,64], model choice), produce a graph, assert connected + undirected + positive weights.
- **Feature: grid-nongrid-classification, Property 2: Generated non-grid graph node counts are in range** — Generate random num_nodes in [9,64], produce graph, assert node count matches.
- **Feature: grid-nongrid-classification, Property 3: Generator produces requested count** — Generate random N in [1,50], run generator, assert output length == N.
- **Feature: grid-nongrid-classification, Property 4: Output JSON schema and naming convention** — Generate graphs, serialize to JSON, validate schema and name prefix.
- **Feature: grid-nongrid-classification, Property 5: Correct labeling of combined dataset** — Generate random m, n > 0, create dummy graph lists, combine and label, assert label array correctness.
- **Feature: grid-nongrid-classification, Property 6: Kernel matrices are symmetric with unit diagonal** — Generate random small Q matrices (PSD), build kernel matrix, assert symmetry and diagonal == 1.
- **Feature: grid-nongrid-classification, Property 7: Failed Q computations are excluded consistently** — Generate a mixed list of valid and invalid graphs, run Q computation with error handling, assert lengths match.
- **Feature: grid-nongrid-classification, Property 8: Stratified split preserves class proportions** — Generate random binary label arrays, perform stratified split, assert class ratios are preserved within tolerance.
- **Feature: grid-nongrid-classification, Property 9: Seed determinism for generator** — Generate a random seed, run generator twice, assert outputs are identical.

Each property-based test must be tagged with a comment:
```python
# Feature: grid-nongrid-classification, Property N: <property_text>
```
