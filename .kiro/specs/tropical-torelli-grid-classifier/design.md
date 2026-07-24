# Design Document: Tropical Torelli Grid Classifier

## Overview

This design describes a supervised binary classification pipeline that distinguishes grid-like from non-grid street patterns using Tropical Torelli kernels (TTE and TTW). The pipeline lives entirely in a new dedicated folder `grid_classifier/` at the repository root. It imports shared utilities (`compute_Q`, `ktte`, `kttw`, `pad_Q_matrices`, `ensure_unique_edge_weights`, `extract_local_graph_by_radius`, `has_cycle`) from their existing locations and does not modify any existing files.

The pipeline flow is:

1. Generate synthetic grid graphs (positive class) and non-grid graphs (negative class)
2. Extract real OSM street patches for both classes
3. Compute Q matrices, discard trees, normalize
4. Build pairwise kernel matrices (TTE / TTW) with padding
5. Optionally combine multi-scale kernels
6. Train `SVC(kernel="precomputed")` with stratified split
7. Tune hyperparameters via grid search + cross-validation
8. Report accuracy, precision, recall, F1

```mermaid
flowchart TD
    A[Grid Generator] -->|grid graphs + labels=1| D[Dataset]
    B[NonGrid Generator] -->|non-grid graphs + labels=0| D
    C[OSM Extractor] -->|real patches + labels| D
    D --> E[Q Matrix Computation & Filtering]
    E --> F[Q Normalization]
    F --> G[Kernel Matrix Computation]
    G --> H{Multi-scale?}
    H -->|yes| I[Multi-Scale Combiner]
    H -->|no| J[SVM Training & Evaluation]
    I --> J
    J --> K[Hyperparameter Tuner]
    K --> L[Results Report]
```

## Architecture

All new code resides in `grid_classifier/` with the following structure:

```
grid_classifier/
├── __init__.py
├── generators/
│   ├── __init__.py
│   ├── grid_generator.py        # Requirement 1
│   └── nongrid_generator.py     # Requirement 2
├── osm_extractor.py             # Requirement 3
├── q_processing.py              # Requirements 4 & 5 (Q computation, filtering, normalization)
├── kernel.py                    # Requirements 6 & 7 (kernel matrix, multi-scale)
├── classifier.py                # Requirements 8 & 9 (SVM training, tuning)
├── io_utils.py                  # JSON I/O helpers
├── run_pipeline.py              # Main entry point / orchestrator script
├── data/                        # Generated datasets (JSON files)
├── results/                     # Saved models, metrics, logs
└── tests/
    ├── __init__.py
    ├── test_generators.py
    ├── test_q_processing.py
    ├── test_kernel.py
    └── test_classifier.py
```

Imports from existing code use relative paths from the repo root:

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.graph_utils import compute_Q, ktte, kttw, pad_Q_matrices
from src.graph_dataset_preparation import ensure_unique_edge_weights
from boston_example.utils.subgraph_sampling import extract_local_graph_by_radius, has_cycle
```

Design decisions:
- Separate `generators/` sub-package keeps grid and non-grid generation isolated and testable.
- `q_processing.py` combines Q computation, filtering, and normalization since they form a single logical pipeline stage.
- `kernel.py` handles both single-scale and multi-scale kernel computation.
- `classifier.py` owns SVM training, evaluation, and hyperparameter tuning.
- `io_utils.py` centralizes JSON serialization/deserialization for the project graph format.
- `run_pipeline.py` is the orchestrator that wires everything together.

## Components and Interfaces

### 1. `generators/grid_generator.py`

```python
def generate_grid_graphs(
    n_graphs: int = 500,
    min_dim: int = 4,
    max_dim: int = 12,
    edge_removal_prob: float = 0.1,
    perturbation_std: float = 0.15,
    block_removal_prob: float = 0.1,
    seed: int | None = None,
) -> list[nx.Graph]:
    """Generate imperfect grid graphs. Each graph has:
    - Random rows, cols in [min_dim, max_dim]
    - Random edge removal (preserving connectivity + cycles)
    - Gaussian coordinate perturbation
    - Uneven row/col spacing
    - Occasional rectangular block removal
    - Random positive edge weights
    - Verified connected with >= 1 cycle
    Returns list of nx.Graph with graph["name"] set.
    """
```

Internal helpers:
- `_make_base_grid(rows, cols, rng) -> nx.Graph` — creates grid with uneven spacing
- `_perturb_positions(G, std, rng) -> nx.Graph` — adds Gaussian noise to node coords, recomputes edge weights
- `_remove_random_edges(G, prob, rng) -> nx.Graph` — removes edges while preserving connectivity + cycle
- `_remove_block(G, rng) -> nx.Graph` — removes a rectangular block of nodes, checks connectivity + cycle
- `_assign_random_weights(G, rng) -> nx.Graph` — assigns random positive weights

### 2. `generators/nongrid_generator.py`

```python
def generate_nongrid_graphs(
    n_graphs: int = 500,
    seed: int | None = None,
) -> list[nx.Graph]:
    """Generate diverse non-grid graphs cycling through 4 topology types.
    Each graph verified connected with >= 1 cycle.
    """
```

Internal topology generators:
- `_generate_radial(rng) -> nx.Graph` — hub-and-spoke with concentric rings
- `_generate_tree_with_loops(rng) -> nx.Graph` — random tree + added edges to create cycles
- `_generate_irregular_planar(rng) -> nx.Graph` — Delaunay triangulation on random points with edge removal
- `_generate_curvilinear(rng) -> nx.Graph` — smooth curved paths with cul-de-sac branches

### 3. `osm_extractor.py`

```python
def extract_osm_patches(
    cities: list[dict],  # [{"name": str, "coords": (lat, lon), "label": int}, ...]
    n_patches_per_city: int = 50,
    radius: float = 500.0,
    network_type: str = "drive",
    seed: int | None = None,
) -> tuple[list[nx.Graph], list[int]]:
    """Extract real street patches from OSM.
    Uses extract_local_graph_by_radius for radius-based extraction.
    Discards tree subgraphs (no cycles).
    Returns (graphs, labels).
    """
```

### 4. `q_processing.py`

```python
def compute_q_matrices(
    graphs: list[nx.Graph],
    labels: list[int],
) -> tuple[list[np.ndarray], list[int], int]:
    """Compute Q for each graph, discard trees (0x0 Q) and errors.
    Returns (q_matrices, filtered_labels, n_discarded).
    """

def normalize_q(
    Q: np.ndarray,
    method: str = "trace",  # "trace" | "frobenius"
) -> np.ndarray:
    """Normalize Q matrix. Returns original if trace/norm is zero."""

def normalize_q_matrices(
    q_matrices: list[np.ndarray],
    method: str = "trace",
) -> list[np.ndarray]:
    """Normalize a list of Q matrices."""
```

### 5. `kernel.py`

```python
def compute_kernel_matrix(
    q_matrices: list[np.ndarray],
    kernel_fn: str = "tte",  # "tte" | "ttw"
    gamma: float = 1.0,
) -> np.ndarray:
    """Compute symmetric pairwise kernel matrix using ktte or kttw with padding."""

def combine_multiscale_kernels(
    kernel_matrices: list[np.ndarray],
    weights: list[float] | None = None,
) -> np.ndarray:
    """Weighted sum of per-scale kernel matrices. Default: equal weights."""
```

### 6. `classifier.py`

```python
def train_evaluate_svm(
    K: np.ndarray,
    labels: np.ndarray,
    test_size: float = 0.2,
    C: float = 1.0,
    seed: int = 42,
) -> dict:
    """Train SVC(kernel='precomputed'), return metrics dict
    {accuracy, precision, recall, f1, train_idx, test_idx}."""

def hyperparameter_search(
    q_matrices: list[np.ndarray],
    labels: np.ndarray,
    kernel_types: list[str] = ["tte", "ttw"],
    gamma_values: list[float] = [0.001, 0.01, 0.1, 1.0],
    C_values: list[float] = [0.1, 1.0, 10.0, 100.0],
    norm_methods: list[str] = ["trace", "frobenius"],
    cv_folds: int = 5,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    """Grid search with k-fold CV. Returns best params, CV score,
    and test-set metrics after retraining on full train set."""
```

### 7. `io_utils.py`

```python
def graphs_to_json(graphs: list[nx.Graph], path: str) -> None:
    """Save graphs in project JSON format:
    {"graphs": [{"name": ..., "nodes": [...], "edges": [[u,v,w],...]}]}"""

def graphs_from_json(path: str) -> list[nx.Graph]:
    """Load graphs from project JSON format."""
```

### 8. `run_pipeline.py`

Orchestrator script that:
1. Generates or loads grid + non-grid datasets
2. Optionally extracts OSM patches
3. Computes Q matrices, filters, normalizes
4. Computes kernel matrix
5. Runs hyperparameter search
6. Reports results

## Data Models

### Graph JSON Format

Shared across all generators and the OSM extractor:

```json
{
  "graphs": [
    {
      "name": "G1_grid_5x7",
      "nodes": [1, 2, 3, ...],
      "edges": [[1, 2, 0.73], [1, 6, 0.41], ...]
    }
  ]
}
```

- `name`: human-readable identifier
- `nodes`: list of integer node IDs
- `edges`: list of `[u, v, weight]` triples, undirected (stored once per edge)

### Internal Data Structures

| Structure | Type | Description |
|-----------|------|-------------|
| Graph | `nx.Graph` | NetworkX undirected graph with `"weight"` edge attribute and `graph["name"]` |
| Q matrix | `np.ndarray` shape `(g, g)` | Tropical Torelli matrix, PSD. `g = edges - nodes + 1`. Empty `(0, 0)` for trees. |
| Kernel matrix | `np.ndarray` shape `(N, N)` | Symmetric pairwise kernel values, `N` = number of graphs after filtering |
| Labels | `np.ndarray` shape `(N,)` | Binary: `1` = grid, `0` = non-grid |
| Pipeline config | `dict` | Hyperparameters: `kernel_type`, `gamma`, `C`, `norm_method`, `radii`, `weights` |
| Results | `dict` | `{accuracy, precision, recall, f1, best_params, cv_score}` |

### Hyperparameter Search Space

| Parameter | Values | Description |
|-----------|--------|-------------|
| `kernel_type` | `["tte", "ttw"]` | Kernel function |
| `gamma` | `[0.001, 0.01, 0.1, 1.0]` | Kernel bandwidth |
| `C` | `[0.1, 1.0, 10.0, 100.0]` | SVM regularization |
| `norm_method` | `["trace", "frobenius"]` | Q matrix normalization |


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Generator output graphs are connected with at least one cycle

*For any* graph produced by the Grid_Generator, NonGrid_Generator, or OSM_Extractor, the graph must be connected (`nx.is_connected(G) == True`) and contain at least one cycle (`has_cycle(G) == True`).

**Validates: Requirements 1.2, 1.5, 1.7, 1.8, 2.5, 2.6, 3.4, 3.5, 10.4**

### Property 2: All generated graphs have positive edge weights

*For any* graph produced by the Grid_Generator or NonGrid_Generator, every edge weight must be strictly positive (`weight > 0`).

**Validates: Requirements 1.6, 2.7**

### Property 3: Generator output count matches requested count

*For any* positive integer `n`, calling `generate_grid_graphs(n_graphs=n)` returns exactly `n` graphs, and calling `generate_nongrid_graphs(n_graphs=n)` returns exactly `n` graphs.

**Validates: Requirements 1.9, 2.8**

### Property 4: JSON serialization round-trip

*For any* list of valid graphs (with names, integer nodes, and weighted edges), serializing to the project JSON format and deserializing back produces graphs with the same node sets, edge sets, and edge weights.

**Validates: Requirements 1.10, 2.9, 3.7**

### Property 5: Seed determinism

*For any* random seed value, calling a generator or extractor twice with the same seed and parameters produces identical output graphs (same nodes, edges, weights, and ordering).

**Validates: Requirements 1.11, 2.10, 3.9, 8.6**

### Property 6: Q matrix filtering removes all trees

*For any* dataset containing a mix of graphs with cycles and trees, after `compute_q_matrices` filtering, all remaining Q matrices have shape `(g, g)` where `g > 0`, and no 0×0 matrices remain.

**Validates: Requirements 4.2, 10.2**

### Property 7: Normalization produces unit scale

*For any* PSD matrix Q with nonzero trace, `normalize_q(Q, "trace")` produces a matrix with `trace == 1`. *For any* PSD matrix Q with nonzero Frobenius norm, `normalize_q(Q, "frobenius")` produces a matrix with `||Q||_F == 1`.

**Validates: Requirements 5.1, 5.2**

### Property 8: Normalization preserves positive semi-definiteness

*For any* PSD matrix Q, `normalize_q(Q, method)` for either normalization method produces a matrix whose eigenvalues are all non-negative (within numerical tolerance).

**Validates: Requirements 5.5**

### Property 9: Kernel matrix symmetry

*For any* list of Q matrices, `compute_kernel_matrix(q_matrices, kernel_fn, gamma)` produces a symmetric matrix where `K[i,j] == K[j,i]` for all `i, j`, for both TTE and TTW kernel functions.

**Validates: Requirements 6.1, 6.2, 6.4, 6.5**

### Property 10: Multi-scale kernel combination is a weighted sum

*For any* list of kernel matrices `[K_1, ..., K_n]` and weights `[w_1, ..., w_n]`, `combine_multiscale_kernels` returns a matrix equal to `sum(w_i * K_i)`.

**Validates: Requirements 7.4**

### Property 11: Stratified split preserves class proportions

*For any* dataset with binary labels, the stratified train/test split produces training and test sets where the proportion of each class is approximately equal to the overall dataset proportion (within a tolerance determined by dataset size).

**Validates: Requirements 8.2**

### Property 12: Kernel sub-matrix shapes are correct

*For any* kernel matrix K of shape `(N, N)` and a train/test split with `n_train` training indices and `n_test` test indices, `K_train` has shape `(n_train, n_train)` and `K_test` has shape `(n_test, n_train)`.

**Validates: Requirements 8.3**

### Property 13: Evaluation metrics are in valid range

*For any* classification result, accuracy, precision, recall, and F1-score are all in the range `[0.0, 1.0]`.

**Validates: Requirements 8.5**

### Property 14: Non-grid topology types are balanced

*For any* batch of `n` graphs from `generate_nongrid_graphs`, each of the four topology types (radial, tree-with-loops, irregular planar, curvilinear) appears exactly `n // 4` times (plus at most 1 for remainder).

**Validates: Requirements 2.11**

### Property 15: Grid graphs exhibit structural variation

*For any* batch of generated grid graphs (with `n >= 10`), the set of `(num_nodes, num_edges)` pairs is not all identical — i.e., there is variation in graph structure across the batch.

**Validates: Requirements 1.1, 1.3, 1.4, 10.1**

## Error Handling

| Scenario | Component | Behavior |
|----------|-----------|----------|
| Graph is a tree (genus 0) | Grid_Generator, NonGrid_Generator | Discard and regenerate replacement |
| Graph is disconnected | Grid_Generator, NonGrid_Generator | Discard and regenerate replacement |
| `compute_Q` raises exception | `q_processing.compute_q_matrices` | Log warning with graph name, discard graph and label, continue |
| `compute_Q` returns 0×0 | `q_processing.compute_q_matrices` | Discard graph and label, increment discard counter |
| trace(Q) == 0 or ‖Q‖_F == 0 | `q_processing.normalize_q` | Return original Q unchanged |
| OSM subgraph has no cycles | `osm_extractor` | Discard, sample different center node |
| OSM city download fails | `osm_extractor` | Log error, skip city, continue with remaining cities |
| Max regeneration attempts exceeded | Generators | Log warning with count achieved vs requested, return partial list |
| Graph has no valid subgraph at a radius | `kernel.combine_multiscale_kernels` | Exclude graph from combined kernel matrix |
| Empty dataset after filtering | `classifier` | Raise `ValueError` with descriptive message |
| Kernel matrix not positive semi-definite | `classifier` | Log warning, proceed (SVM can handle near-PSD matrices) |

## Testing Strategy

### Property-Based Testing

Use `hypothesis` as the property-based testing library for Python.

Each correctness property maps to a single property-based test with a minimum of 100 iterations. Tests are tagged with comments referencing the design property:

```python
# Feature: tropical-torelli-grid-classifier, Property 1: Generator output graphs are connected with at least one cycle
@given(st.integers(min_value=1, max_value=20))
def test_generator_output_connected_with_cycle(n_graphs):
    ...
```

Property test targets:

| Property | Test Strategy | Generator |
|----------|--------------|-----------|
| P1: Connected + cycle | Generate small batches, verify invariant on each graph | `st.integers` for batch size |
| P2: Positive weights | Generate batches, check all edge weights > 0 | `st.integers` for batch size |
| P3: Output count | Generate with varying n, check len(output) == n | `st.integers` for n |
| P4: JSON round-trip | Generate random graphs, serialize/deserialize, compare | Custom graph strategy |
| P5: Seed determinism | Generate with same seed twice, compare outputs | `st.integers` for seed |
| P6: Q filtering | Create mixed dataset (trees + cyclic), verify no 0×0 Q remains | Custom graph+tree strategy |
| P7: Normalization unit scale | Generate random PSD matrices, normalize, check trace/norm | Custom PSD matrix strategy |
| P8: Normalization PSD | Generate random PSD matrices, normalize, check eigenvalues ≥ 0 | Custom PSD matrix strategy |
| P9: Kernel symmetry | Generate lists of Q matrices, compute kernel, check K == K.T | Custom Q matrix list strategy |
| P10: Multi-scale weighted sum | Generate random kernel matrices + weights, verify sum | `st.lists` of matrices + floats |
| P11: Stratified split | Generate binary label arrays, split, check proportions | `st.lists` of 0/1 labels |
| P12: Sub-matrix shapes | Generate K + split indices, check shapes | `st.integers` for sizes |
| P13: Metrics range | Run classifier on small synthetic data, check [0,1] | Small generated datasets |
| P14: Topology balance | Generate non-grid batches, count types | `st.integers` for batch size |
| P15: Grid variation | Generate grid batches, check structural diversity | `st.integers` for batch size |

### Unit Testing

Unit tests complement property tests for specific examples and edge cases:

- Edge case: normalizing a zero matrix returns it unchanged (Req 5.3)
- Edge case: `compute_q_matrices` with a graph that raises an exception continues processing (Req 4.3)
- Edge case: multi-scale combiner excludes graphs with no valid subgraph at a radius (Req 7.6)
- Example: label assignment (grid=1, non-grid=0) (Req 8.1)
- Example: hyperparameter search output contains `best_params` and `cv_score` (Req 9.6)
- Example: hyperparameter search explores both kernel types and both normalization methods (Req 9.1, 9.4)
- Integration: full pipeline runs end-to-end on a small synthetic dataset without errors

### Test Configuration

- Framework: `pytest`
- Property testing: `hypothesis` with `@settings(max_examples=100)`
- Test location: `grid_classifier/tests/`
- Each property test file references the design property number in a comment tag
- Tag format: `# Feature: tropical-torelli-grid-classifier, Property {N}: {title}`
