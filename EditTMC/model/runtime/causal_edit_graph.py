"""Old EditTMC draft features evaluated on an executed edit prefix."""

import numpy as np
import torch

from ..connectivity_actor_critic import ConnectivityActorCritic
from ..connectivity_rl_state import ConnectionAction, ConnectionDraft
from ..reactant_geometry import ReactantEditScope
from .edit_sequence_tokens import OPERATIONS, STOP, SLOTS

CONTACT_CHANNELS = (0, 5, 6, 7, 8, 9, 10)


def initial_draft(source):
    source = source.copy()
    source.r_edit_scope = ReactantEditScope(
        float("inf"), tuple(range(source.n_atoms)), (), policy="all_atoms"
    )
    return ConnectionDraft.from_source(source, use_effective_edits=True)


def token_action(token, metal):
    op, i, j = map(int, token)
    if op == STOP:
        return ConnectionAction("STOP", "global")
    verb, kind = OPERATIONS[op]
    return ConnectionAction(verb, kind, (i, j) if kind == "ordinary" else (i, j, metal))


def contacts(draft):
    size = draft.source.n_atoms
    f = np.zeros((size, size, 13), dtype=np.int16)
    ConnectivityActorCritic.fill_contacts(f, draft)
    return f


def snapshot(draft, reference):
    """Store only atom pairs whose current channels or initial contacts are nonzero."""
    f = contacts(draft)
    locked, f[..., 11], f[..., 12] = draft.protection()
    degree = draft.adjacency().sum(1)
    active = np.zeros_like(locked)
    active[list(draft.active_atoms)] = True
    nodes = np.stack(
        (
            f[..., 0].sum(1) / 8,
            f[..., 1:9:2].sum((1, 2)) / 8,
            f[..., 2:9:2].sum((1, 2)) / 8,
            degree / 8,
            degree == 0,
            active,
            locked,
        ),
        -1,
    )
    n = len(nodes)
    i, j = np.where((f.any(-1) | reference.any(-1)) & ~np.eye(n, dtype=bool))
    delta = f[i, j][:, CONTACT_CHANNELS] - reference[i, j][:, CONTACT_CHANNELS]
    raw, eff = draft.edits, draft.effective_edit_count()
    budget = (
        np.array(
            [raw, 6 - raw, draft.min_edits, eff, max(draft.min_edits - eff, 0), raw - eff], dtype=np.float32
        )
        / 6
    )
    return (nodes.astype(np.float32), np.stack((i, j), axis=1).astype(np.int16), f[i, j], delta, budget)


def pack_snapshots(graphs, n, device):
    """Pack variable-length lists of pre-action graphs in sample/slot order."""
    nodes = np.zeros((len(graphs), n, 7), dtype=np.float32)
    indices, features, deltas, budgets, slots = [], [], [], [], []
    for k, (row, slot, graph) in enumerate(graphs):
        node, ij, feat, delta, budget = graph
        nodes[k, : len(node)] = node
        indices.append(np.column_stack((np.full(len(ij), k, dtype=np.int32), ij)))
        features.append(feat)
        deltas.append(delta)
        budgets.append(budget)
        slots.append((row, slot))
    arrays = [
        nodes,
        np.concatenate(indices).astype(np.int64),
        np.concatenate(features),
        np.concatenate(deltas),
        np.stack(budgets),
        np.array(slots, dtype=np.int64),
    ]
    return tuple(torch.from_numpy(a).to(device) for a in arrays)


def cache_prefixes(row, source):
    """Visit actual verified prefixes, sharing snapshots only after comparing all features."""
    root = initial_draft(source)
    reference = contacts(root)
    actions = [token_action(t, int(row["inputs"]["metal_index"])) for t in row["tokens"] if t[0] < STOP]
    graphs, prefixes, unique = [], {}, {}

    def visit(draft, prefix, suffixes):
        graph = snapshot(draft, reference)
        signature = tuple(x.tobytes() for x in graph)
        if signature not in unique:
            unique[signature] = len(graphs)
            graphs.append(graph)
        prefixes[prefix] = unique[signature]
        children = {}
        for suffix in suffixes:
            if suffix:
                children.setdefault(suffix[0], []).append(suffix[1:])
        for index, tails in children.items():
            child = draft.clone()
            child.apply(actions[int(index)])
            visit(child, prefix + index, tails)

    visit(root, "", [s[: SLOTS - 1] for s in row["orders"]])
    return dict(graphs=graphs, prefixes=prefixes)
