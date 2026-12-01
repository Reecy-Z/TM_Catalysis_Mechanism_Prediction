"""Keep the archived greedy slot; rank distinct legal endpoints by best beam trajectory."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from EditTMC.model.causal_graph_edit_sequence import CausalGraphEditSequence
from EditTMC.model.connectivity_rl_state import STOP as STOP_ACTION
from EditTMC.model.reactant_geometry import endpoint_geometry_inputs
from EditTMC.model.runtime.causal_edit_graph import initial_draft, contacts, snapshot, pack_snapshots, token_action
from EditTMC.model.runtime.conservative_graph_data import endpoint_state
from EditTMC.model.runtime.edit_sequence_tokens import (
    MASK,
    SLOTS,
    STOP,
    OPERATIONS,
    pack_reactants,
    replay_actions,
)

from EditTMC.model.runtime.connectivity_exact_graph import binary_connectivity_equivalent

WIDTH = 30


def move(inputs, device):
    return {k: move(v, device) if isinstance(v, dict) else v.to(device) for k, v in inputs.items()}


def expand(t, count):
    return t.expand(count, *t.shape[1:])


def legal_mask(draft, i, j):
    mask = np.zeros((STOP, len(i)), dtype=bool)
    add, remove = draft.ordinary_masks()
    mask[0], mask[1] = add[i, j], remove[i, j]
    n = draft.source.n_atoms
    for action in draft.site_actions():
        if (action.verb, action.kind) in OPERATIONS:
            a, b = sorted(action.atoms[:2])
            mask[OPERATIONS.index((action.verb, action.kind)), a * (2 * n - a - 1) // 2 + b - a - 1] = True
    return mask


def consider(pool, draft, actions, score, greedy_graph):
    if len(pool) >= 4 and score <= pool[-1][0]:
        return
    graph = draft.adjacency()
    equivalent = lambda other: binary_connectivity_equivalent(draft.source.symbols, graph, other)
    if greedy_graph is not None and equivalent(greedy_graph):
        return
    for idx, (previous, other, _) in enumerate(pool):
        if equivalent(other):
            if previous >= score:
                return
            pool.pop(idx)
            break
    pool.append((score, graph, actions))
    pool.sort(key=lambda item: -item[0])
    del pool[4:]


@torch.inference_mode()
def search(model, source, inputs, greedy_graph):
    mem = model.condition(inputs)
    device = mem.atoms.device
    metal = int(inputs["metal_index"][0])
    n = source.n_atoms
    pi, pj = np.triu_indices(n, 1)
    drafts = [initial_draft(source)]
    ref = contacts(drafts[0])
    history = torch.full((1, SLOTS, 3), -1, device=device, dtype=torch.long)
    history[..., 0] = MASK
    context = mem.atoms.new_zeros(1, SLOTS, mem.atoms.size(-1))
    prefix_scores = np.zeros(1)
    pool = []
    for step in range(SLOTS):
        size = len(drafts)
        memory = replace(
            mem,
            atoms=expand(mem.atoms, size),
            atom_mask=expand(mem.atom_mask, size),
            sites=expand(mem.sites, size),
            site_mask=expand(mem.site_mask, size),
        )
        graphs = pack_snapshots([(r, step, snapshot(d, ref)) for r, d in enumerate(drafts)], n, device)
        graph_inputs = {
            k: expand(inputs[k], size) for k in ("elements", "total_charge", "metal_index", "atom_mask")
        }
        graph = model.graph_features(graph_inputs, graphs)
        context[:, step] = graph[0][:, step]
        hidden, logits = model.decode(memory, history, None, graph_context=context)
        op_lp = logits[:, step].log_softmax(-1)
        stop = op_lp[:, STOP].cpu().numpy() + prefix_scores
        for row in np.argsort(-stop, kind="stable"):
            if not np.isfinite(stop[row]) or (len(pool) == 4 and stop[row] <= pool[-1][0]):
                break
            draft = drafts[row]
            if draft.action_allowed(STOP_ACTION):
                consider(pool, draft, [*draft.history, STOP_ACTION.to_dict()], float(stop[row]), greedy_graph)
        scores = []
        for k in range(STOP):
            ops = torch.full_like(history[..., 0], k)
            logits = model.site_logits(memory, hidden[:, step : step + 1], ops[:, :1])[:, 0]
            logits = logits + model.graph_site_scores(hidden, ops, memory, graph)
            scores.append(logits.log_softmax(-1) + op_lp[:, k, None])
        joint = torch.stack(scores, dim=1).cpu().numpy() + prefix_scores[:, None, None]
        legal = np.stack([legal_mask(d, pi, pj) for d in drafts])
        joint[~legal | ~np.isfinite(joint)] = -np.inf
        values = joint.ravel()
        # Stable secondary sort by prefix, operation and site on tied scores.
        threshold = np.partition(values, max(0, len(values) - WIDTH))[max(0, len(values) - WIDTH)]
        ids = np.flatnonzero((values >= threshold) & np.isfinite(values))
        best = ids[np.argsort(-values[ids], kind="stable")[:WIDTH]]
        if len(pool) == 4:
            best = best[values[best] > pool[-1][0]]
        if not len(best):
            break
        parents, kinds, sites = np.unravel_index(best, joint.shape)
        tokens = np.column_stack((kinds, pi[sites], pj[sites]))
        children = []
        for ix, (p, t) in enumerate(zip(parents, tokens)):
            child = drafts[p].clone()
            child.apply(token_action(t, metal))
            if step == SLOTS - 1:
                assert child.done
                consider(pool, child, child.history, float(values[best[ix]]), greedy_graph)
            else:
                children.append(child)
        if not children:
            break
        idx = torch.as_tensor(parents, device=device)
        history = history.index_select(0, idx)
        history[:, step] = torch.as_tensor(tokens, device=device)
        context = context.index_select(0, idx)
        prefix_scores = values[best]
        drafts = children
    return pool


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = CausalGraphEditSequence(**checkpoint["config"]["decoder"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, endpoint, device, beam=True):
    source = endpoint_state(endpoint)[0]
    inputs = pack_reactants([source])
    inputs.update(endpoint_geometry_inputs(source, endpoint))
    inputs = move(inputs, device)
    actions, error = model.sample(inputs, source=source)
    primary = replay_actions(source, actions) if error is None else None
    candidates = [(primary, actions, error)]
    if beam:
        candidates.extend((graph, edits, None) for _, graph, edits in search(model, source, inputs, primary))
    return [
        dict(rank=i, actions=a, error=e, edges=None if g is None else np.argwhere(np.triu(g, 1)).tolist())
        for i, (g, a, e) in enumerate(candidates, 1)
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Predict distinct product connectivity graphs from a reactant"
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--greedy-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    record = json.loads(args.input.read_text())
    model = load_model(args.checkpoint, args.device)
    print(
        json.dumps(
            predict(model, record.get("reactant", record), args.device, not args.greedy_only), indent=2
        )
    )


if __name__ == "__main__":
    main()
