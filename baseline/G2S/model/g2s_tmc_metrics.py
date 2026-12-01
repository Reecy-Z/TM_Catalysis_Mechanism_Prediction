"""Metrics shared with EditTMC where possible. Targets used ONLY for scoring."""

from collections import Counter
import numpy as np
import networkx as nx
from .g2s_tmc_data import TOKENS, EOS, deserialize
from EditTMC.model.connectivity_rl_state import ConnectionDraft
from EditTMC.model.runtime.connectivity_endpoint_equivalence import endpoint_graph, equivalent_graphs


def binary_graph(s):
    g = nx.Graph()
    for i, e in enumerate(s.symbols):
        g.add_node(i, label="atom:" + e)
    adj = (s.covalent + s.directional + s.directional.T) > 0
    for i, j in np.argwhere(np.triu(adj, 1)):
        g.add_edge(int(i), int(j), role="connection")
    # Same exact H quotient as the EditTMC endpoint metric.
    leaves = {}
    for i in list(g):
        if g.nodes[i]["label"] == "atom:H" and g.degree(i) == 1:
            j = next(iter(g[i]))
            if g.nodes[j]["label"] != "atom:H":
                leaves.setdefault(j, []).append(i)
    for j, hs in leaves.items():
        g.nodes[j]["label"] += "|terminal_H:" + str(len(hs))
        g.remove_nodes_from(hs)
    return g


def electronic_graph(s):
    g = nx.DiGraph()
    for i, e in enumerate(s.symbols):
        g.add_node(i, label=f"{e}:{s.diagonal[i]}")
    adj = (s.covalent + s.directional + s.directional.T) > 0
    for i, j in np.argwhere(adj):
        g.add_edge(int(i), int(j), role=f"{s.covalent[i, j]}:{s.directional[i, j]}")
    leaves = {}
    for i in list(g):
        if s.symbols[i] == "H" and len(list(g.successors(i))) == 1:
            j = next(iter(g.successors(i)))
            if s.symbols[j] != "H":
                key = (j, g.nodes[i]["label"], g.edges[i, j]["role"], g.edges[j, i]["role"])
                leaves.setdefault(key, []).append(i)
    extras = {}
    for key, hs in sorted(leaves.items()):
        extras.setdefault(key[0], []).append((key[1:], len(hs)))
        g.remove_nodes_from(hs)
    for j, extra in extras.items():
        g.nodes[j]["label"] += str(extra)
    return g


def score_tokens(ids, source, target):
    result = dict(
        syntax_valid=False,
        atom_conserved=False,
        charge_conserved=False,
        electrons_conserved=False,
        equivalent_graph_match=False,
        equivalent_graph_and_units_match=False,
        equivalent_complete_be_match=False,
        unit_decode_valid=False,
    )
    tokens = [TOKENS[i] for i in ids]
    if EOS not in tokens:
        return dict(**result, error="no_EOS")
    try:
        p = deserialize(tokens)
    except Exception as e:
        return dict(**result, error="decode: " + str(e))
    result.update(
        syntax_valid=True,
        atom_conserved=Counter(p.symbols) == Counter(source.symbols),
        charge_conserved=p.charge == source.charge,
        electrons_conserved=p.electron_total() == source.electron_total(),
    )
    if not result["atom_conserved"]:
        return result
    result["equivalent_graph_match"] = equivalent_graphs(binary_graph(p), binary_graph(target))
    result["equivalent_complete_be_match"] = p.charge == target.charge and equivalent_graphs(
        electronic_graph(p), electronic_graph(target)
    )
    try:
        pd = ConnectionDraft.from_source(p)
        td = ConnectionDraft.from_source(target)
        result["unit_decode_valid"] = True
        result["equivalent_graph_and_units_match"] = equivalent_graphs(endpoint_graph(pd), endpoint_graph(td))
    except Exception as e:
        result["unit_error"] = str(e)
    return result


def summarize(rows):
    names = [
        "syntax_valid",
        "atom_conserved",
        "charge_conserved",
        "electrons_conserved",
        "unit_decode_valid",
        "equivalent_graph_match",
        "equivalent_graph_and_units_match",
        "equivalent_complete_be_match",
    ]
    return dict(
        pairs=len(rows),
        **{
            name: dict(
                correct=sum(bool(r.get(name)) for r in rows),
                accuracy=sum(bool(r.get(name)) for r in rows) / max(1, len(rows)),
            )
            for name in names
        },
    )
