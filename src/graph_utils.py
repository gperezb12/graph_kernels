
from typing import Hashable, Iterator, List, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

EdgeRef = Tuple[Hashable, Hashable] | Tuple[Hashable, Hashable, Hashable]
NonTreeEdgeRecord = (
    Tuple[Hashable, Hashable, float]
    | Tuple[Hashable, Hashable, Hashable, float]
)

def plot_weighted_graph(G: nx.Graph, seed: int = 42) -> None:
    """Plot an undirected weighted NetworkX graph with edge weights.

    Parameters
    ----------
    G : networkx.Graph
        Undirected weighted graph with numeric "weight" edge attributes.
    seed : int, optional
        Seed for layout reproducibility.
    """
    pos = nx.spring_layout(G, seed=seed)

    nx.draw(
        G,
        pos,
        with_labels=False,
        node_size=20,
        node_color="lightblue",
        font_size=10,
        edge_color="gray"
    )

    
    edge_labels = nx.get_edge_attributes(G, "weight")
    '''
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        font_size=10
    )
    '''
    plt.show()

def _deterministic_orient(
    u: Hashable,
    v: Hashable,
) -> Tuple[Hashable, Hashable]:
    """Return a stable orientation using node ordering as fallback."""
    if u == v:
        return (u, v)
    try:
        return (u, v) if u < v else (v, u)
    except TypeError:
        return (u, v) if repr(u) < repr(v) else (v, u)


def _undirected_edge_key(u: Hashable, v: Hashable) -> frozenset:
    """Hashable key for undirected edge membership checks."""
    return frozenset((u, v))


def _edge_id(
    u: Hashable,
    v: Hashable,
    key: Hashable | None,
) -> Tuple[frozenset, Hashable | None]:
    """ID for an undirected edge preserving multigraph edge keys."""
    return (_undirected_edge_key(u, v), key)


def _iter_edges_with_keys(
    G: nx.Graph,
) -> Iterator[Tuple[Hashable, Hashable, Hashable | None, dict]]:
    """Yield edges as (u, v, key, data) for graph and multigraph inputs."""
    if G.is_multigraph():
        for u, v, key, data in G.edges(keys=True, data=True):
            yield u, v, key, data
        return

    for u, v, data in G.edges(data=True):
        yield u, v, None, data


def _edge_ref(
    u: Hashable,
    v: Hashable,
    key: Hashable | None,
    *,
    include_keys: bool,
) -> EdgeRef:
    """Build an oriented edge reference, keyed only for multigraphs."""
    if include_keys:
        return (u, v, key)
    return (u, v)


def _edge_ref_endpoints(edge: EdgeRef) -> Tuple[Hashable, Hashable]:
    """Return endpoints from an edge reference."""
    return (edge[0], edge[1])


def _edge_ref_key(edge: EdgeRef) -> Hashable | None:
    """Return key from an edge reference (None for simple graphs)."""
    if len(edge) == 3:
        return edge[2]
    return None


def _non_tree_edge_ref(edge: NonTreeEdgeRecord) -> EdgeRef:
    """Return the edge reference part of a non-tree edge record."""
    if len(edge) == 4:
        u, v, key, _ = edge
        return (u, v, key)
    u, v, _ = edge
    return (u, v)


def _resolve_edge_key(
    G: nx.Graph,
    u: Hashable,
    v: Hashable,
    key: Hashable | None = None,
) -> Hashable | None:
    """Resolve an edge key on multigraphs using deterministic fallback."""
    if not G.is_multigraph():
        return None
    if key is not None:
        return key

    keyed_data = G[u][v]
    if len(keyed_data) == 1:
        return next(iter(keyed_data))
    return min(keyed_data, key=lambda candidate: repr(candidate))


def _edge_weight(
    G: nx.Graph,
    u: Hashable,
    v: Hashable,
    key: Hashable | None = None,
) -> float:
    """Return edge weight for graph or multigraph edges."""
    if G.is_multigraph():
        resolved_key = _resolve_edge_key(G, u, v, key=key)
        return float(G[u][v][resolved_key]["weight"])

    return float(G[u][v]["weight"])


def _other_tree_incident_length(
    T: nx.Graph,
    endpoint: Hashable,
    excluded_neighbor: Hashable,
) -> float:
    """Length of the shortest tree edge at endpoint excluding endpoint-excluded_neighbor.

    In the canonical-orientation statement this value is unique ("the other edge").
    When degree > 2 in the tree, we use the shortest candidate to keep orientation
    deterministic.
    """
    candidates = [
        _edge_weight(T, endpoint, nbr)
        for nbr in T.neighbors(endpoint)
        if nbr != excluded_neighbor
    ]
    if not candidates:
        return 0.0
    return min(candidates)


def orient_edge(
    u: Hashable,
    v: Hashable,
    *,
    T: nx.Graph | None = None,
    tree_edge: bool | None = None,
) -> Tuple[Hashable, Hashable]:
    """Return an oriented edge.

    Parameters
    ----------
    u, v : Hashable
        Endpoints of the edge.
    T : networkx.Graph, optional
        Spanning tree used for canonical orientation.
    tree_edge : bool, optional
        Whether (u, v) is a tree edge in T.

    Returns
    -------
    tuple
        Oriented edge (source, target).

    Notes
    -----
    If T/tree_edge are provided, apply canonical orientation:
    1) Tree edge e=(u,v): compute omega(u), omega(v) as lengths of the
       other incident tree edges; orient low->high.
    2) Non-tree edge e=(u,v): compute omega(u), omega(v) as lengths of the
       first tree edges on the unique u-v path in T; orient low->high.
    Ties (non-generic lengths) fall back to deterministic node ordering.
    """
    if T is None or tree_edge is None:
        return _deterministic_orient(u, v)

    if tree_edge:
        omega_u = _other_tree_incident_length(T, endpoint=u, excluded_neighbor=v)
        omega_v = _other_tree_incident_length(T, endpoint=v, excluded_neighbor=u)
    else:
        if u == v:
            return (u, v)
        path = nx.shortest_path(T, source=u, target=v)
        omega_u = _edge_weight(T, path[0], path[1])
        omega_v = _edge_weight(T, path[-1], path[-2])

    if omega_u < omega_v:
        return (u, v)
    if omega_u > omega_v:
        return (v, u)
    return _deterministic_orient(u, v)

def compute_mst_and_edge_order(
    G: nx.Graph,
) -> Tuple[
    nx.Graph,
    List[EdgeRef],
    List[EdgeRef],
    List[NonTreeEdgeRecord],
]:
    """Compute a minimum spanning tree and a deterministic edge ordering.

    Parameters
    ----------
    G : networkx.Graph
        Undirected weighted graph with numeric "weight" edge attributes.

    Returns
    -------
    T : networkx.Graph
        Minimum spanning tree of G.
    ordered_edges : list of tuple
        Oriented edges e1,...,em with tree edges first, then non-tree edges.
        For multigraphs, each tuple includes the edge key as (u, v, key).
    tree_edges : list of tuple
        First n-1 canonically oriented tree edges sorted by ascending weight.
        For multigraphs, each tuple includes the edge key.
    non_tree_edges : list of tuple
        Remaining g edges sorted by ascending weight:
        - Graph: (u, v, weight)
        - MultiGraph: (u, v, key, weight)
    """
    include_keys = G.is_multigraph()
    T = nx.minimum_spanning_tree(G, weight="weight")

    tree_edges_with_weights: List[Tuple[EdgeRef, float]] = []
    tree_edge_ids = set()
    for u, v, key, d in _iter_edges_with_keys(T):
        ou, ov = orient_edge(u, v, T=T, tree_edge=True)
        tree_edges_with_weights.append(
            (_edge_ref(ou, ov, key, include_keys=include_keys), float(d["weight"]))
        )
        tree_edge_ids.add(_edge_id(u, v, key if include_keys else None))

    tree_edges_with_weights.sort(
        key=lambda entry: (
            entry[1],
            repr(entry[0][0]),
            repr(entry[0][1]),
            repr(_edge_ref_key(entry[0])),
        )
    )
    tree_edges = [edge_ref for edge_ref, _ in tree_edges_with_weights]

    non_tree_edges: List[NonTreeEdgeRecord] = []
    for u, v, key, d in _iter_edges_with_keys(G):
        edge_id = _edge_id(u, v, key if include_keys else None)
        if edge_id in tree_edge_ids:
            continue

        ou, ov = orient_edge(u, v, T=T, tree_edge=False)
        weight = float(d["weight"])
        if include_keys:
            non_tree_edges.append((ou, ov, key, weight))
        else:
            non_tree_edges.append((ou, ov, weight))

    if include_keys:
        non_tree_edges.sort(
            key=lambda x: (x[3], repr(x[0]), repr(x[1]), repr(x[2]))
        )
        ordered_edges = tree_edges + [(u, v, key) for u, v, key, _ in non_tree_edges]
    else:
        non_tree_edges.sort(key=lambda x: (x[2], repr(x[0]), repr(x[1])))
        ordered_edges = tree_edges + [(u, v) for u, v, _ in non_tree_edges]

    return T, ordered_edges, tree_edges, non_tree_edges

def fundamental_cycle(
    T: nx.Graph,
    edge: EdgeRef,
) -> List[EdgeRef]:
    """Return the oriented edge list for the fundamental cycle of an edge.

    Parameters
    ----------
    T : networkx.Graph
        A tree (typically an MST of the original graph).
    edge : tuple
        Non-tree edge that closes a unique cycle with T:
        - Graph: (u, v)
        - MultiGraph: (u, v, key)

    Returns
    -------
    list of tuple
        Oriented edges forming the fundamental cycle.
    """
    include_keys = T.is_multigraph()
    if include_keys and len(edge) != 3:
        raise ValueError("For MultiGraph trees, edge must include its key.")

    u, v = _edge_ref_endpoints(edge)
    non_tree_key = _edge_ref_key(edge)
    path = nx.shortest_path(T, source=u, target=v)

    cycle = []
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        oa, ob = orient_edge(a, b, T=T, tree_edge=True)
        tree_key = _resolve_edge_key(T, a, b) if include_keys else None
        cycle.append(_edge_ref(oa, ob, tree_key, include_keys=include_keys))

    ou, ov = orient_edge(u, v, T=T, tree_edge=False)
    cycle.append(_edge_ref(ou, ov, non_tree_key, include_keys=include_keys))
    return cycle

def cycle_edge_incidence_matrix(
    G: nx.Graph,
) -> Tuple[np.ndarray, List[EdgeRef]]:
    """Build the cycle-edge incidence matrix for the fundamental cycles.

    Parameters
    ----------
    G : networkx.Graph
        Undirected weighted graph with numeric "weight" edge attributes.

    Returns
    -------
    M : numpy.ndarray
        Binary matrix of shape (g, m) marking edges in each fundamental cycle.
    ordered_edges : list of tuple
        Oriented edges e1,...,em consistent with the columns of M.
        For multigraphs, each edge tuple includes its key.
    """
    T, ordered_edges, tree_edges, non_tree_edges = compute_mst_and_edge_order(G)

    g = len(non_tree_edges)
    m = len(ordered_edges)

    edge_index = {e: i for i, e in enumerate(ordered_edges)}

    M = np.zeros((g, m))

    for i, non_tree_edge in enumerate(non_tree_edges):
        cycle = fundamental_cycle(T, _non_tree_edge_ref(non_tree_edge))

        for e in cycle:
            j = edge_index[e]
            M[i, j] = 1  # orientation fixed, matches paper example

    return M, ordered_edges

def length_matrices(
    G: nx.Graph,
    ordered_edges: Sequence[EdgeRef],
    tree_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute diagonal length matrices for tree and non-tree edges.

    Parameters
    ----------
    G : networkx.Graph
        Undirected weighted graph with numeric "weight" edge attributes.
    ordered_edges : sequence of tuple
        Oriented edges in the order e1,...,em.
        For multigraphs, each edge tuple includes its key.
    tree_size : int
        Number of tree edges (typically n - 1).

    Returns
    -------
    L_T : numpy.ndarray
        Diagonal matrix of tree edge lengths.
    L_g : numpy.ndarray
        Diagonal matrix of non-tree edge lengths.
    """
    lengths = []
    for edge in ordered_edges:
        u, v = _edge_ref_endpoints(edge)
        key = _edge_ref_key(edge)
        lengths.append(_edge_weight(G, u, v, key=key))

    L = np.diag(lengths)

    L_T = L[:tree_size, :tree_size]
    L_g = L[tree_size:, tree_size:]

    return L_T, L_g

def compute_Q(G: nx.Graph) -> np.ndarray:
    """Compute the Q matrix for the graph's fundamental cycle space.

    Parameters
    ----------
    G : networkx.Graph
        Undirected weighted graph with numeric "weight" edge attributes.

    Returns
    -------
    numpy.ndarray
        The matrix Q = M_T L_T M_T^T + L_g.
    """
    M, ordered_edges = cycle_edge_incidence_matrix(G)
    n = G.number_of_nodes()
    tree_size = n - 1

    L_T, L_g = length_matrices(G, ordered_edges, tree_size)

    M_T = M[:, :tree_size]

    Q = M_T @ L_T @ M_T.T + L_g
    return Q

def pad_Q_matrices(Q1: np.ndarray, Q2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-pad the smaller Q matrix so both have the same shape.

    Parameters
    ----------
    Q1, Q2 : numpy.ndarray
        Square matrices to be padded to a common size.

    Returns
    -------
    Q1_padded, Q2_padded : numpy.ndarray
        Padded copies of Q1 and Q2 with matching dimensions.
    """
    n1 = Q1.shape[0]
    n2 = Q2.shape[0]
    g0 = max(n1, n2)

    Q1_pad = np.zeros((g0, g0))
    Q2_pad = np.zeros((g0, g0))

    Q1_pad[:n1, :n1] = Q1
    Q2_pad[:n2, :n2] = Q2

    return Q1_pad, Q2_pad

def match_Q_dimensions(
    Q1: np.ndarray,
    Q2: np.ndarray,
    strategy: str = "pad",
    random_state: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match dimensions of Q1 and Q2 using either padding or random submatrix extraction.

    Parameters
    ----------
    Q1, Q2 : numpy.ndarray
        Square PSD matrices.
    strategy : str, optional
        "pad" (default) or "random_submatrix".
    random_state : int or None
        Seed for reproducibility when using random_submatrix.

    Returns
    -------
    Q1_new, Q2_new : numpy.ndarray
        Matrices with identical shape.
    """
    n1 = Q1.shape[0]
    n2 = Q2.shape[0]

    if strategy == "pad":
        return pad_Q_matrices(Q1, Q2)

    if strategy == "random_submatrix":
        rng = np.random.default_rng(random_state)

        g0 = min(n1, n2)

        def extract(Q, target_dim):
            n = Q.shape[0]
            if n == target_dim:
                return Q
            indices = rng.choice(n, size=target_dim, replace=False)
            indices = np.sort(indices)
            return Q[np.ix_(indices, indices)]

        Q1_new = extract(Q1, g0)
        Q2_new = extract(Q2, g0)

        return Q1_new, Q2_new

    raise ValueError("strategy must be 'pad' or 'random_submatrix'")


def _symmetric_matrix_sqrt(Q: np.ndarray) -> np.ndarray:
    """Matrix square root for symmetric PSD matrices via eigen-decomposition."""
    eigvals, eigvecs = np.linalg.eigh(Q)
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T

def ktte(
    Q1: np.ndarray,
    Q2: np.ndarray,
    gamma: float = 1.0,
    strategy: str = "pad",
    random_state: int | None = None,
) -> float:
    """Tropical Torelli–Euclidean kernel.

    Parameters
    ----------
    Q1, Q2 : numpy.ndarray
        SPD / PSD matrices (square).
    gamma : float, optional
        Kernel bandwidth.

    Returns
    -------
    float
        Kernel value.
    """
    Q1p, Q2p = match_Q_dimensions(
        Q1, Q2, strategy=strategy, random_state=random_state
    )
    diff = Q1p - Q2p

    # Q is symmetric, so use diagonal + upper triangle only.
    diag_sq = np.sum(np.diag(diff) ** 2)
    upper_sq = np.sum(diff[np.triu_indices_from(diff, k=1)] ** 2)
    frob_sq = diag_sq + 2.0 * upper_sq
    print( f'Forbenius Product {frob_sq}')
    return np.exp(-gamma * frob_sq)

def kttw(
    Q1: np.ndarray,
    Q2: np.ndarray,
    gamma: float = 1.0,
    strategy: str = "pad",
    random_state: int | None = None,
) -> float:
    """Tropical Torelli–Wasserstein kernel using matrix square roots.

    Parameters
    ----------
    Q1, Q2 : numpy.ndarray
        PSD matrices of the same shape.
    gamma : float, optional
        Kernel bandwidth.

    Returns
    -------
    float
        k_TTW(Q1, Q2).
    """
    Q1, Q2 = match_Q_dimensions(
        Q1, Q2, strategy=strategy, random_state=random_state
    )

    sqrtQ1 = _symmetric_matrix_sqrt(Q1)
    middle = sqrtQ1 @ Q2 @ sqrtQ1
    middle = 0.5 * (middle + middle.T)

    middle_eigs = np.linalg.eigvalsh(middle)
    middle_eigs = np.clip(middle_eigs, a_min=0.0, a_max=None)
    trace_sqrt_middle = np.sum(np.sqrt(middle_eigs))

    W2 = (
        np.trace(Q1)
        + np.trace(Q2)
        - 2.0 * trace_sqrt_middle
    )

    # numerical safety: imaginary parts should be ~0
    W2 = np.real(W2)

    return np.exp(-gamma * W2)
