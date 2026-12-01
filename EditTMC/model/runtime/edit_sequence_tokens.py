"""Six-slot encoding for the all-atom verified EditTMC trajectories."""

import torch

SLOTS = 6
OPERATIONS = tuple((verb, kind) for kind in ("ordinary", "pi", "sigma_XH") for verb in ("ADD", "REMOVE"))
STOP, PAD, MASK = range(len(OPERATIONS), len(OPERATIONS) + 3)


def pack_actions(actions, metal_index, atom_count):
    """Encode one witness in reactant atom order. Unit atoms are (i,j,M)."""
    if not 1 <= len(actions) <= SLOTS:
        raise ValueError("Expected one to six trajectory slots")
    tokens = torch.tensor([[PAD, -1, -1]] * SLOTS)
    stopped = False
    for slot, action in enumerate(actions):
        verb, kind, atoms = action["verb"], action["kind"], action["atoms"]
        if verb == "STOP":
            if slot == 0 or slot != len(actions) - 1 or kind != "global" or atoms:
                raise ValueError("Expected a single terminal STOP after at least one edit")
            tokens[slot, 0] = STOP
            stopped = True
            continue
        opcode = OPERATIONS.index((verb, kind))
        if len(atoms) != (2 if kind == "ordinary" else 3):
            raise ValueError("Wrong number of atoms for edit")
        i, j = sorted(atoms[:2])
        if not 0 <= i < j < atom_count:
            raise ValueError("Invalid edit site indices")
        if kind != "ordinary" and (atoms[2] != metal_index or metal_index in (i, j)):
            raise ValueError("Unit edit must specify two donors and the reactant metal")
        tokens[slot] = torch.tensor([opcode, i, j])
    if not stopped and len(actions) < SLOTS:
        raise ValueError("Short verified trajectories must end with STOP")
    return tokens


def unpack_actions(tokens, metal_index):
    """Decode a completed trajectory for ConnectionDraft replay."""
    actions = []
    stopped = False
    for opcode, i, j in tokens.tolist():
        if stopped and opcode == PAD:
            continue
        if stopped or not 0 <= opcode <= STOP:
            raise ValueError("Invalid control token in completed trajectory")
        if opcode == STOP:
            if not actions:
                raise ValueError("Empty edit trajectory")
            actions.append(dict(verb="STOP", kind="global", atoms=[]))
            stopped = True
        else:
            verb, kind = OPERATIONS[opcode]
            atoms = [i, j] if kind == "ordinary" else [i, j, int(metal_index)]
            actions.append(dict(verb=verb, kind=kind, atoms=atoms))
    return actions


def pack_reactants(sources):
    """Build the conditioning inputs for training or generation from R alone."""
    from .connectivity_feature_cache import cached_graph_inputs

    packed = cached_graph_inputs(sources, alphatmc_rings=True)
    inputs = packed["inputs"]
    inputs["source_topology"] = packed["topology"]
    return inputs


def pack_batch(sources, trajectories):
    """Pack reactants separately from the six-slot supervised targets."""
    inputs = pack_reactants(sources)
    targets = [
        pack_actions(actions, m, source.n_atoms)
        for source, actions, m in zip(sources, trajectories, inputs["metal_index"].tolist(), strict=True)
    ]
    return inputs, torch.stack(targets)


def replay_actions(source, actions):
    """Return the endpoint adjacency, raising ValueError on the first illegal edit."""
    from ..connectivity_rl_state import ConnectionAction, ConnectionDraft
    from ..reactant_geometry import ReactantEditScope

    reactant = source.copy()
    reactant.r_edit_scope = ReactantEditScope(
        float("inf"), tuple(range(source.n_atoms)), (), policy="all_atoms"
    )
    draft = ConnectionDraft.from_source(reactant, use_effective_edits=True)
    for action in actions:
        draft.apply(ConnectionAction(action["verb"], action["kind"], tuple(action["atoms"])))
    if not draft.done:
        raise ValueError("Incomplete trajectory")
    return draft.adjacency()
