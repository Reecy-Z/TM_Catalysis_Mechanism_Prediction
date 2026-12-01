"""Exact element/adjacency/coordination-unit equivalence, ignoring atom mapping.

This is an endpoint topology metric, not electronic-state or stereochemical
equivalence. WL is only a prefilter; every merge requires exact isomorphism.
"""

import networkx as nx
import numpy as np
from .connectivity_exact_graph import attributed_graphs_equivalent


def endpoint_graph(draft, include_units=True):
    graph = nx.Graph()
    for i, z in enumerate(draft.source.symbols):
        graph.add_node(i, label="atom:" + z)
    for i, j in np.argwhere(np.triu(draft.adjacency(), 1)):
        graph.add_edge(int(i), int(j), role="connection")
    if include_units:
        for index, key in enumerate(sorted(draft.bound_sites)):
            site = draft.sites[key]
            node = ("unit", index)
            graph.add_node(node, label="unit:" + site.kind)
            graph.add_edge(node, int(site.metal), role="acceptor")
            for atom in site.atoms:
                graph.add_edge(node, int(atom), role="member")
    # Exact quotient of interchangeable terminal H leaves. H in a coordination
    # hyperedge has degree > 1 and stays explicit. H2 and free H stay explicit.
    leaves = {}
    for node, attr in list(graph.nodes(data=True)):
        if attr["label"] != "atom:H" or graph.degree(node) != 1:
            continue
        neighbor = next(iter(graph[node]))
        if (
            not graph.nodes[neighbor]["label"].startswith("atom:")
            or graph.nodes[neighbor]["label"] == "atom:H"
        ):
            continue
        leaves.setdefault(neighbor, []).append(node)
    for node, hydrogens in leaves.items():
        graph.nodes[node]["label"] += "|terminal_H:" + str(len(hydrogens))
        graph.remove_nodes_from(hydrogens)
    return graph


def signature(graph):
    return nx.weisfeiler_lehman_graph_hash(graph, node_attr="label", edge_attr="role", iterations=4)


def equivalent_graphs(a, b):
    return (
        a.number_of_nodes() == b.number_of_nodes()
        and a.number_of_edges() == b.number_of_edges()
        and signature(a) == signature(b)
        and attributed_graphs_equivalent(a, b, node_keys=("label",), edge_keys=("role",))
    )


class EquivalentEndpointBank(dict):
    """Same values interface as the old terminal bank; one best path per class."""

    def __init__(self, include_units=True):
        super().__init__()
        self.include_units = include_units
        self.buckets = {}
        self.graphs = {}
        self.merged = 0

    def retain(self, score, draft):
        graph = endpoint_graph(draft, self.include_units)
        key = signature(graph)
        for index in self.buckets.get(key, []):
            if equivalent_graphs(graph, self.graphs[index]):
                self.merged += 1
                if score > self[index][0]:
                    self[index] = (score, draft)
                return
        index = len(self)
        self[index] = (score, draft)
        self.graphs[index] = graph
        self.buckets.setdefault(key, []).append(index)
