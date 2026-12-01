"""Pack the current reactant graph for the EditTMC actor."""

import numpy as np
import torch
from .conservative_edit_data import _atomic_numbers, _metal_index, pack_states
from .tmc_be_hierarchical_flow import ligand_ring_membership


def graph_inputs(states, *, include_ring_features=True):
    """Only current chemistry. No XYZ, target topology, corruption masks or traces."""
    typed = pack_states(states)
    b, n = typed["diagonal"].shape
    elements = torch.zeros(b, n, dtype=torch.long)
    mask = torch.zeros(b, n, dtype=torch.bool)
    assignments = torch.full((b, n), -1, dtype=torch.long)
    metals = []
    # Components after removing metal, without constructing ring-shape/XYZ data.
    for k, s in enumerate(states):
        m = _metal_index(s.symbols)
        metals.append(m)
        elements[k, : s.n_atoms] = _atomic_numbers(s.symbols)
        mask[k, : s.n_atoms] = True
        assignments[k, m] = 0
        c = s.covalent.copy()
        c[m, :] = 0
        c[:, m] = 0
        group = 1
        for root in range(s.n_atoms):
            if assignments[k, root] >= 0:
                continue
            assignments[k, root] = group
            stack = [root]
            while stack:
                i = stack.pop()
                for j in np.flatnonzero(c[i]):
                    if assignments[k, j] < 0:
                        assignments[k, j] = group
                        stack.append(int(j))
            group += 1
    cov = typed["covalent"].clone()
    for k, m in enumerate(metals):
        cov[k, m, :] = 0
        cov[k, :, m] = 0
    ring = ligand_ring_membership(elements, cov, mask) if include_ring_features else torch.zeros_like(mask)
    assignment = torch.nn.functional.one_hot(assignments.clamp_min(0)).float() * mask[..., None]
    counts = assignment.sum(1)
    inputs = dict(
        elements=elements,
        source_covalent=typed["covalent"],
        source_diagonal=typed["diagonal"],
        source_directional=typed["directional"],
        atom_mask=mask,
        metal_index=torch.tensor(metals),
        total_charge=torch.tensor([s.charge for s in states]),
        task_id=torch.zeros(b, dtype=torch.long),
        atom_to_super=assignments,
        atom_in_ring=ring,
    )
    return dict(
        inputs=inputs, topology=dict(assignment=assignment, counts=counts.clamp_min(1), super_mask=counts > 0)
    )
