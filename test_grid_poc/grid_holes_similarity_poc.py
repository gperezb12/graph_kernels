#!/usr/bin/env python3
"""Proof of concept: compare a target street graph to an ideal grid by hole count.

Method:
1) Prepare target graph with weighted, connected, undirected edges.
2) Compute Q and normalize with Frobenius norm: Q / ||Q||_F.
3) Count holes (cycle rank / genus): g = m - n + c.
4) Build a perfect rectangular grid with the same number of holes.
5) Compute normalized Q for the ideal grid.
6) Compute ktte and kttw between target and ideal grid.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np


def _resolve_project_root() -> Path:
    """Find project root robustly so src imports work from any working directory."""
    here = Path.cwd().resolve()
    if (here / "src").exists():
        return here
    if (here.parent / "src").exists():
        return here.parent
    # Fallback for script location when called from elsewhere.
    script_parent = Path(__file__).resolve().parents[1]
    if (script_parent / "src").exists():
        return script_parent
    raise RuntimeError("Could not locate project root containing 'src/'.")


PROJECT_ROOT = _resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# Avoid matplotlib cache permission warnings when graph_utils is imported.
_mpl_cache_dir = PROJECT_ROOT / "test_grid_poc" / ".mplconfig"
_mpl_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_cache_dir))
_cache_home = PROJECT_ROOT / "test_grid_poc" / ".cache"
_cache_home.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_home))

from src.graph_dataset_preparation import ensure_unique_edge_weights
from src.graph_utils import compute_Q, ktte, kttw


def load_graphs_from_json(path: Path) -> list[nx.Graph]:
    """Load graphs from JSON with format:
    {
      "graphs": [
        {"name": "...", "nodes": [...], "edges": [[u, v, weight], ...]}
      ]
    }
    """
    payload = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(payload, dict):
        graph_specs = payload.get("graphs")
    elif isinstance(payload, list):
        graph_specs = payload
    else:
        raise ValueError("JSON must be a list or a dict containing 'graphs'.")

    if not isinstance(graph_specs, list):
        raise ValueError("Could not find a valid graph list in JSON.")

    graphs: list[nx.Graph] = []
    for idx, spec in enumerate(graph_specs, start=1):
        if not isinstance(spec, dict):
            raise ValueError(f"Graph at index {idx - 1} is not an object.")

        graph_name = str(spec.get("name", f"G{idx}"))
        nodes = spec.get("nodes", [])
        edges = spec.get("edges", [])
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError(
                f"Graph {graph_name!r} must define list fields 'nodes' and 'edges'."
            )

        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        for edge in edges:
            if not isinstance(edge, (list, tuple)) or len(edge) != 3:
                raise ValueError(
                    f"Graph {graph_name!r} has invalid edge {edge!r}; expected [u, v, weight]."
                )
            u, v, w = edge
            graph.add_edge(u, v, weight=float(w))
        graph.graph["name"] = graph_name
        graphs.append(graph)

    return graphs


def download_osm_graph(
    lat: float,
    lon: float,
    dist: float,
    network_type: str = "drive",
) -> nx.Graph:
    """Download a street graph from OSM and return an undirected simple graph."""
    try:
        import osmnx as ox
    except Exception as exc:  # pragma: no cover (depends on optional dependency)
        raise RuntimeError(
            "osmnx is required for --osm-point mode but is not available."
        ) from exc

    ox.settings.use_cache = True
    ox.settings.log_console = False
    graph = ox.graph_from_point((lat, lon), dist=dist, network_type=network_type)
    graph = ox.convert.to_undirected(graph)
    graph = nx.Graph(graph)
    graph.graph["name"] = f"osm_{lat:.5f}_{lon:.5f}_{network_type}"
    return graph


def _normalize_length_to_weight(graph: nx.Graph) -> nx.Graph:
    """If 'weight' is missing, map edge 'length' to [0, 1] and store as 'weight'."""
    out = graph.copy()
    has_weight = all("weight" in data for _, _, data in out.edges(data=True))
    if has_weight:
        for _, _, data in out.edges(data=True):
            data["weight"] = float(data["weight"])
        return out

    has_length = all("length" in data for _, _, data in out.edges(data=True))
    if has_length:
        lengths = [float(data["length"]) for _, _, data in out.edges(data=True)]
        min_l = min(lengths)
        max_l = max(lengths)
        for _, _, data in out.edges(data=True):
            length = float(data["length"])
            if max_l > min_l:
                weight = (length - min_l) / (max_l - min_l)
            else:
                weight = 0.5
            data["weight"] = float(weight)
        return out

    for _, _, data in out.edges(data=True):
        data["weight"] = 1.0
    return out


def prepare_target_graph(graph: nx.Graph) -> nx.Graph:
    """Prepare graph for compute_Q.

    Steps:
    - Convert to undirected simple graph.
    - Keep largest connected component.
    - Ensure edge attribute 'weight' exists and is numeric.
    - Ensure unique edge weights.
    """
    undirected = graph if not graph.is_directed() else graph.to_undirected(as_view=False)
    simple = nx.Graph(undirected)

    if simple.number_of_nodes() == 0:
        raise ValueError("Graph has no nodes.")
    if simple.number_of_edges() == 0:
        raise ValueError("Graph has no edges.")

    largest_nodes = max(nx.connected_components(simple), key=len)
    connected = simple.subgraph(largest_nodes).copy()

    weighted = _normalize_length_to_weight(connected)
    unique = ensure_unique_edge_weights([weighted], epsilon=1e-8)[0]
    return unique


def cycle_rank(graph: nx.Graph) -> int:
    """Compute cycle rank (graph genus / number of holes): m - n + c."""
    m = graph.number_of_edges()
    n = graph.number_of_nodes()
    c = nx.number_connected_components(graph)
    return int(m - n + c)


def best_factor_pair(n: int) -> tuple[int, int]:
    """Return factor pair (a, b) with a*b=n and minimal |a-b|."""
    if n <= 0:
        raise ValueError("n must be positive.")
    best: tuple[int, int] | None = None
    for a in range(1, int(math.isqrt(n)) + 1):
        if n % a != 0:
            continue
        b = n // a
        if best is None or abs(b - a) < abs(best[1] - best[0]):
            best = (a, b)
    assert best is not None
    return best


def build_perfect_grid_with_holes(holes: int) -> tuple[nx.Graph, int, int]:
    """Build a rectangular ideal grid with exactly `holes` internal cells.

    For a rows x cols rectangular grid:
        holes = (rows - 1) * (cols - 1)
    """
    if holes < 0:
        raise ValueError("holes must be >= 0.")

    if holes == 0:
        rows, cols = 1, 2
    else:
        a, b = best_factor_pair(holes)
        rows, cols = a + 1, b + 1

    grid = nx.grid_2d_graph(rows, cols)
    out = nx.Graph()

    # Deterministic, unique edge weights.
    for idx, (u, v) in enumerate(sorted(grid.edges()), start=1):
        out.add_edge(u, v, weight=float(idx))

    # Convert to integer labels in a stable sorted order and preserve original
    # (row, col) coordinates for plotting/debugging.
    out = nx.convert_node_labels_to_integers(
        out,
        first_label=1,
        ordering="sorted",
        label_attribute="grid_coord",
    )
    for node, data in out.nodes(data=True):
        row, col = data["grid_coord"]
        data["grid_row"] = int(row)
        data["grid_col"] = int(col)

    out.graph["name"] = f"ideal_grid_{rows}x{cols}_holes_{holes}"
    return out, rows, cols


def normalize_Q_fro(Q: np.ndarray) -> np.ndarray:
    """Normalize matrix by Frobenius norm (if non-zero)."""
    frob = float(np.linalg.norm(Q, ord="fro"))
    if frob == 0.0:
        return Q
    return Q / frob


def compare_graph_to_ideal_grid(
    graph: nx.Graph,
    gamma: float,
) -> dict[str, float | int | str]:
    """Run full POC comparison pipeline for one graph."""
    target = prepare_target_graph(graph)
    holes = cycle_rank(target)

    ideal_grid, rows, cols = build_perfect_grid_with_holes(holes)
    ideal_grid = ensure_unique_edge_weights([ideal_grid], epsilon=1e-8)[0]

    Q_target = normalize_Q_fro(compute_Q(target))
    Q_grid = normalize_Q_fro(compute_Q(ideal_grid))

    result = {
        "graph_name": str(target.graph.get("name", "target_graph")),
        "n_nodes": int(target.number_of_nodes()),
        "n_edges": int(target.number_of_edges()),
        "holes": int(holes),
        "target_q_dim": int(Q_target.shape[0]),
        "ideal_rows": int(rows),
        "ideal_cols": int(cols),
        "ideal_q_dim": int(Q_grid.shape[0]),
        "gamma": float(gamma),
        "ktte": float(ktte(Q_target, Q_grid, gamma=gamma)),
        "kttw": float(kttw(Q_target, Q_grid, gamma=gamma)),
    }
    return result


def write_csv(path: Path, rows: Iterable[dict[str, float | int | str]]) -> None:
    rows = list(rows)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="POC: compare graph to ideal grid with same hole count using ktte/kttw."
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input-json",
        type=Path,
        help="Path to JSON file with graph list (same format as synthetic_grid_graphs.json).",
    )
    source.add_argument(
        "--osm-point",
        nargs=2,
        type=float,
        metavar=("LAT", "LON"),
        help="Download one OSM street graph from point (lat lon).",
    )

    parser.add_argument(
        "--graph-index",
        type=int,
        default=0,
        help="Graph index when using --input-json and not running --all. Default: 0.",
    )
    parser.add_argument(
        "--graph-name",
        type=str,
        default=None,
        help="Graph name when using --input-json (overrides --graph-index).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all graphs from JSON and print aggregate summary.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.01,
        help="Kernel gamma for ktte/kttw. Default: 0.01.",
    )
    parser.add_argument(
        "--dist",
        type=float,
        default=300.0,
        help="OSM radius in meters for --osm-point mode. Default: 300.",
    )
    parser.add_argument(
        "--network-type",
        type=str,
        default="drive",
        help="OSM network_type for --osm-point mode. Default: drive.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional CSV path for results.",
    )
    return parser.parse_args()


def _pick_graph(graphs: list[nx.Graph], graph_index: int, graph_name: str | None) -> nx.Graph:
    if graph_name is not None:
        for g in graphs:
            if str(g.graph.get("name")) == graph_name:
                return g
        raise ValueError(f"Graph with name {graph_name!r} was not found.")

    if graph_index < 0 or graph_index >= len(graphs):
        raise IndexError(
            f"--graph-index out of range: {graph_index} (valid: 0..{len(graphs) - 1})"
        )
    return graphs[graph_index]


def main() -> None:
    args = parse_args()

    results: list[dict[str, float | int | str]]

    if args.input_json is not None:
        graphs = load_graphs_from_json(args.input_json)
        if args.all:
            results = [compare_graph_to_ideal_grid(g, gamma=args.gamma) for g in graphs]
        else:
            graph = _pick_graph(graphs, args.graph_index, args.graph_name)
            results = [compare_graph_to_ideal_grid(graph, gamma=args.gamma)]
    else:
        assert args.osm_point is not None
        lat, lon = args.osm_point
        graph = download_osm_graph(
            lat=lat,
            lon=lon,
            dist=args.dist,
            network_type=args.network_type,
        )
        results = [compare_graph_to_ideal_grid(graph, gamma=args.gamma)]

    if args.output_csv is not None:
        write_csv(args.output_csv, results)
        print(f"Saved results to: {args.output_csv}")

    for row in results:
        print(
            " | ".join(
                [
                    f"name={row['graph_name']}",
                    f"holes={row['holes']}",
                    f"ideal={row['ideal_rows']}x{row['ideal_cols']}",
                    f"ktte={row['ktte']:.6f}",
                    f"kttw={row['kttw']:.6f}",
                ]
            )
        )

    if len(results) > 1:
        ktte_values = np.array([float(r["ktte"]) for r in results], dtype=float)
        kttw_values = np.array([float(r["kttw"]) for r in results], dtype=float)
        print(
            f"\nSummary: n={len(results)} | "
            f"ktte mean={ktte_values.mean():.6f} median={np.median(ktte_values):.6f} | "
            f"kttw mean={kttw_values.mean():.6f} median={np.median(kttw_values):.6f}"
        )


if __name__ == "__main__":
    main()
