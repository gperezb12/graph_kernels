"""Generate synthetic non-grid graphs for binary classification experiments.

Produces graphs using four models (Erdős-Rényi, Barabási-Albert,
Watts-Strogatz, random tree) with node counts in [9, 64], matching the
size range of the grid graphs in synthetic_grid_graphs.json.

Usage:
    python create_nongrid_jsons.py [--seed SEED] [--num-graphs N]
"""

import argparse
import json
import math
import random
from itertools import cycle
from pathlib import Path

import networkx as nx

MIN_NODES = 9
MAX_NODES = 30
MAX_RETRIES = 50
MODELS = ["erdos_renyi", "barabasi_albert", "watts_strogatz", "random_tree"]


def generate_nongrid_graph(num_nodes: int, model: str, rng: random.Random) -> nx.Graph:
    """Generate a single connected non-grid graph.

    Args:
        num_nodes: Target node count in [9, 64].
        model: One of 'erdos_renyi', 'barabasi_albert', 'watts_strogatz', 'random_tree'.
        rng: Random number generator for reproducibility.

    Returns:
        Connected, undirected, weighted nx.Graph.
    """
    n = num_nodes
    seed = rng.randint(0, 2**31 - 1)

    for _ in range(MAX_RETRIES):
        if model == "erdos_renyi":
            # Target ~2x tree edges for moderate density
            p = min(1.0, 4.0 / n) if n > 1 else 1.0
            G = nx.erdos_renyi_graph(n, p, seed=seed)
            seed = rng.randint(0, 2**31 - 1)

        elif model == "barabasi_albert":
            m = max(1, int(math.sqrt(n)))
            G = nx.barabasi_albert_graph(n, m, seed=seed)
            seed = rng.randint(0, 2**31 - 1)

        elif model == "watts_strogatz":
            k = max(2, int(math.log2(n)))
            # k must be even for watts_strogatz
            if k % 2 != 0:
                k += 1
            G = nx.watts_strogatz_graph(n, k, 0.3, seed=seed)
            seed = rng.randint(0, 2**31 - 1)

        elif model == "random_tree":
            # nx.random_tree was removed; use random_labeled_tree (nx >= 3.x)
            # or fall back to Prüfer sequence for older versions
            try:
                G = nx.random_labeled_tree(n, seed=seed)
            except AttributeError:
                prufer = [rng.randint(0, n - 1) for _ in range(n - 2)]
                G = nx.from_prufer_sequence(prufer)
            seed = rng.randint(0, 2**31 - 1)
            # Trees are always connected, no retry needed
            break

        else:
            raise ValueError(f"Unknown model: {model!r}")

        if nx.is_connected(G):
            break
    else:
        # Fallback: use a random tree (always connected)
        try:
            G = nx.random_labeled_tree(n, seed=seed)
        except AttributeError:
            prufer = [rng.randint(0, n - 1) for _ in range(n - 2)]
            G = nx.from_prufer_sequence(prufer)

    # Relabel nodes to start from 1 (consistent with grid graphs)
    mapping = {old: old + 1 for old in G.nodes()}
    G = nx.relabel_nodes(G, mapping)

    # Ensure at least one cycle (genus >= 1) so compute_Q is well-defined.
    # If the graph is a tree, add one extra edge between non-adjacent nodes.
    if G.number_of_edges() == G.number_of_nodes() - 1:
        nodes = list(G.nodes())
        non_edges = [(u, v) for u, v in nx.non_edges(G)]
        if non_edges:
            u, v = non_edges[rng.randint(0, len(non_edges) - 1)]
            G.add_edge(u, v, weight=rng.random())

    # Assign random positive edge weights
    for u, v in G.edges():
        G[u][v]["weight"] = rng.random()

    return G


def graph_to_json(G: nx.Graph, name: str) -> dict:
    """Convert graph to JSON-serializable dict (same format as create_jsons.py)."""
    nodes = sorted(list(G.nodes()))
    edges = []
    for u, v, data in G.edges(data=True):
        if u > v:
            u, v = v, u
        edges.append([int(u), int(v), float(data["weight"])])
    return {"name": name, "nodes": nodes, "edges": edges}


def main(num_graphs: int = 1000, seed: int | None = None) -> None:
    """Generate num_graphs non-grid graphs and save to synthetic_nongrid_graphs.json."""
    rng = random.Random(seed)
    model_cycle = cycle(MODELS)

    graphs_json = {"graphs": []}

    for i in range(num_graphs):
        model = next(model_cycle)
        num_nodes = rng.randint(MIN_NODES, MAX_NODES)
        G = generate_nongrid_graph(num_nodes, model, rng)
        name = f"G{i + 1}_{model}_{num_nodes}"
        graphs_json["graphs"].append(graph_to_json(G, name))

    out_path = Path(__file__).parent / "synthetic_nongrid_graphs.json"
    with open(out_path, "w") as f:
        json.dump(graphs_json, f, indent=2)

    print(f"Saved {num_graphs} non-grid graphs to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic non-grid graphs.")
    parser.add_argument("--num-graphs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    main(num_graphs=args.num_graphs, seed=args.seed)
