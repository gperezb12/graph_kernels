# Grid-Holes Similarity POC

This folder is an isolated proof of concept for the method:

1. Take a target street graph.
2. Compute `Q`, then normalize with Frobenius norm: `Q / ||Q||_F`.
3. Count graph holes (cycle rank): `g = m - n + c`.
4. Build a perfect rectangular grid with the same number of holes.
5. Compute normalized `Q` for that ideal grid.
6. Compute `ktte` and `kttw` between the two normalized `Q` matrices.

No existing project files are modified by this POC.

## Script

- `grid_holes_similarity_poc.py`

## Usage

From project root:

```bash
python test_grid_poc/grid_holes_similarity_poc.py \
  --input-json test_grid_no_2/synthetic_grid_graphs.json \
  --graph-index 0
```

Evaluate all graphs in a JSON file:

```bash
python test_grid_poc/grid_holes_similarity_poc.py \
  --input-json test_grid_no_2/synthetic_grid_graphs.json \
  --all \
  --output-csv test_grid_poc/results_all.csv
```

Optional OSM street network mode (requires `osmnx` and internet):

```bash
python test_grid_poc/grid_holes_similarity_poc.py \
  --osm-point 40.7549 -73.9840 \
  --dist 300 \
  --network-type drive
```

## Output

For each graph, the script prints:

- target graph name
- hole count
- ideal grid dimensions
- `ktte`
- `kttw`

When `--all` is used, it also prints aggregate mean and median.

