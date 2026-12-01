"""Exact element-colored binary connectivity comparison via compiled BLISS.

No coordinates, bond orders, charge or stereochemistry enter this comparison.
This is the terminal no-change check, not full TMC-BE equivalence.
"""

from collections import Counter

import igraph as ig
import numpy as np


def attributed_graphs_equivalent(a, b, *, node_keys=None, edge_keys=None):
    """Exact simple attributed (di)graph equality using colored edge gadgets.

    Direction is retained by distinct tail/head colors. Node and edge attribute
    roles have disjoint colors. Attributes here are hashable scalar values.
    No stereochemistry or electron attributes are silently discarded.
    """
    if a.is_multigraph() or b.is_multigraph():
        raise ValueError("Parallel-edge graphs need an explicit representation")
    if a.is_directed() != b.is_directed() or len(a) != len(b) or a.number_of_edges() != b.number_of_edges():
        return False

    def attrs(d, keys):
        return tuple(sorted(d.items())) if keys is None else tuple((k, d[k]) for k in keys)

    def encode(g):
        nodes = list(g)
        lookup = {v: i for i, v in enumerate(nodes)}
        labels = [("node", attrs(g.nodes[v], node_keys)) for v in nodes]
        edges = []
        for u, v, d in g.edges(data=True):
            value = attrs(d, edge_keys)
            j = len(labels)
            if g.is_directed():
                labels.extend([("tail", value), ("head", value)])
                edges.extend([(lookup[u], j), (j, j + 1), (j + 1, lookup[v])])
            else:
                labels.append(("edge", value))
                edges.extend([(lookup[u], j), (j, lookup[v])])
        return labels, edges

    la, ea = encode(a)
    lb, eb = encode(b)
    if Counter(la) != Counter(lb):
        return False
    palette = {label: i for i, label in enumerate(dict.fromkeys(la + lb))}
    ga = ig.Graph(n=len(la), edges=ea)
    gb = ig.Graph(n=len(lb), edges=eb)
    return bool(ga.isomorphic_bliss(gb, color1=[palette[x] for x in la], color2=[palette[x] for x in lb]))


def binary_connectivity_equivalent(symbols, left, right):
    """Compare two undirected graphs on the same element-indexed atom inventory.

    Fast invariants can only reject. Positive results require equality of the
    matrices or the exact compiled BLISS test; hashes are never used as proof.
    """
    n = len(symbols)
    arrays = []
    for value in (left, right):
        a = np.asarray(value)
        if a.shape != (n, n) or not np.isin(a, (0, 1)).all():
            raise ValueError("Expected a binary square atom adjacency matrix")
        if not np.array_equal(a, a.T) or np.diag(a).any():
            raise ValueError("Expected undirected connectivity without self edges")
        arrays.append(a.astype(bool, copy=False))
    a, b = arrays
    if np.array_equal(a, b):
        return True
    if a.sum() != b.sum():
        return False
    if Counter(zip(symbols, a.sum(axis=1))) != Counter(zip(symbols, b.sum(axis=1))):
        return False
    palette = {symbol: i for i, symbol in enumerate(sorted(set(symbols)))}
    colors = [palette[s] for s in symbols]
    ga, gb = [ig.Graph(n=n, edges=np.argwhere(np.triu(x, 1)).tolist(), directed=False) for x in arrays]
    return bool(ga.isomorphic_bliss(gb, color1=colors, color2=colors))
