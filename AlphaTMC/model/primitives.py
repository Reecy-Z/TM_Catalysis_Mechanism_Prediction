"""Shared full-atom chemistry and topology primitives; no experimental model."""

from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

_MAX_Z = 118

_TRANSITION_METAL_Z = tuple(range(21, 31)) + tuple(range(39, 49)) + tuple(range(72, 81))


def _pair_mask(mask: torch.Tensor) -> torch.Tensor:
    n = mask.shape[1]
    eye = torch.eye(n, dtype=torch.bool, device=mask.device)[None]
    return mask[:, :, None] & mask[:, None, :] & ~eye


def _time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 2:
        raise ValueError("time_dim must be at least 2")
    t = t.reshape(-1).float()
    half = dim // 2
    frequencies = torch.exp(
        -math.log(1000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1)
    )
    phase = 1000.0 * t[:, None] * frequencies[None]
    embedding = torch.cat((phase.sin(), phase.cos()), dim=-1)
    return F.pad(embedding, (0, dim - embedding.shape[-1]))


def _rbf(distance: torch.Tensor, dim: int, cutoff: float) -> torch.Tensor:
    centers = torch.linspace(0.0, cutoff, dim, device=distance.device, dtype=distance.dtype)
    width = cutoff / max(dim, 1)
    return torch.exp(-(((distance[..., None] - centers) / width) ** 2))


@dataclass(frozen=True)
class TMCBEChannels:
    """Lossless, chemically interpretable channels of a directed TMC-BE matrix."""

    diagonal: torch.Tensor
    covalent: torch.Tensor
    donation_out: torch.Tensor
    donation_in: torch.Tensor

    def reconstruct(self) -> torch.Tensor:
        matrix = self.covalent + self.donation_out
        return matrix + torch.diag_embed(self.diagonal)


def decompose_tmc_be(
    tmc_be: torch.Tensor, mask: torch.Tensor | None = None, *, validate: bool = True
) -> TMCBEChannels:
    """Split ``B`` into diagonal, symmetric covalency and directed donation.

    ``B`` may be integer or floating point, but entries must be finite and
    non-negative.  The decomposition remains differentiable for floating input.
    """
    if tmc_be.ndim != 3 or tmc_be.shape[-1] != tmc_be.shape[-2]:
        raise ValueError("tmc_be must have shape [batch, atoms, atoms]")
    if validate and not torch.isfinite(tmc_be).all():
        raise ValueError("tmc_be contains non-finite values")
    if validate and bool((tmc_be < 0).any()):
        raise ValueError("tmc_be entries must be non-negative")
    bsz, n_atoms, _ = tmc_be.shape
    if mask is None:
        mask = torch.ones(bsz, n_atoms, dtype=torch.bool, device=tmc_be.device)
    if mask.shape != (bsz, n_atoms):
        raise ValueError("mask must have shape [batch, atoms]")
    valid_pair = mask[:, :, None] & mask[:, None, :]
    offdiag = ~torch.eye(n_atoms, dtype=torch.bool, device=tmc_be.device)[None]
    matrix = tmc_be * valid_pair.to(tmc_be.dtype)
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    no_diag = matrix * offdiag.to(matrix.dtype)
    covalent = torch.minimum(no_diag, no_diag.transpose(1, 2))
    donation_out = (no_diag - covalent).clamp_min(0)
    return TMCBEChannels(
        diagonal=diagonal,
        covalent=covalent,
        donation_out=donation_out,
        donation_in=donation_out.transpose(1, 2),
    )


def _metal_mask(elements: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(elements, dtype=torch.bool)
    for atomic_number in _TRANSITION_METAL_Z:
        result |= elements == atomic_number
    return result


class NodePairUpdate(nn.Module):
    """Outer-sum update of the pair track from the evolving node features.

    Triangle multiplication only recombines existing pair entries; this module
    writes what the node track has learned (after attention / chemistry
    messages) back into ``pair(i, j)`` so the attention bias and the pair
    conditioning of later layers are not frozen at the encoder output.
    """

    def __init__(self, node_dim: int, pair_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(node_dim)
        self.left = nn.Linear(node_dim, pair_dim)
        self.right = nn.Linear(node_dim, pair_dim, bias=False)
        self.out = nn.Linear(pair_dim, pair_dim)
        nn.init.normal_(self.out.weight, std=1e-2)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        z = self.norm(h)
        update = F.silu(self.left(z)[:, :, None] + self.right(z)[:, None, :])
        return self.out(update) * pair_mask[..., None].to(update.dtype)


class AtomEncoder(nn.Module):
    def __init__(
        self,
        node_dim: int,
        time_dim: int,
        max_be_value: int,
        *,
        time_embedding: bool = True,
        ring_membership: bool = False,
    ):
        super().__init__()
        self.max_be_value = max_be_value
        self.element = nn.Embedding(_MAX_Z + 1, node_dim, padding_idx=0)
        self.ligand_diagonal = nn.Embedding(max_be_value + 2, node_dim, padding_idx=0)
        self.metal_diagonal = nn.Embedding(max_be_value + 2, node_dim, padding_idx=0)
        self.ring_membership = ring_membership
        self.summary = nn.Sequential(
            nn.Linear(5 + int(ring_membership), node_dim), nn.SiLU(), nn.Linear(node_dim, node_dim)
        )
        self.time = nn.Linear(time_dim, node_dim) if time_embedding else None
        self.norm = nn.LayerNorm(node_dim)
        self.time_dim = time_dim

    def forward(self, elements, channels, time, mask, atom_in_ring=None):
        z = elements.clamp(0, _MAX_Z)
        diagonal_index = channels.diagonal.round().long().clamp(0, self.max_be_value)
        # Reserve zero for padding: a real atom with B_ii=0 is still a distinct
        # and chemically meaningful diagonal category.
        diagonal_index = torch.where(mask, diagonal_index + 1, torch.zeros_like(diagonal_index))
        diagonal_index = diagonal_index.clamp_max(self.max_be_value + 1)
        metal = _metal_mask(elements) & mask
        element_embedding = self.element(z)
        diagonal = torch.where(
            metal[..., None], self.metal_diagonal(diagonal_index), self.ligand_diagonal(diagonal_index)
        )
        cov_degree = (channels.covalent > 0).sum(2).float()
        cov_order = channels.covalent.sum(2).float()
        out_e = channels.donation_out.sum(2).float()
        in_e = channels.donation_in.sum(2).float()
        self_e = channels.diagonal.float()
        summary = torch.stack((cov_degree, cov_order, out_e, in_e, self_e), dim=-1).to(
            element_embedding.dtype
        )
        if self.ring_membership:
            if atom_in_ring is None or atom_in_ring.shape != mask.shape:
                raise ValueError("Ring-aware AtomEncoder requires an atom_in_ring mask")
            ring = atom_in_ring.to(device=mask.device, dtype=torch.bool) & mask & ~metal
            summary = torch.cat((summary, ring[..., None].to(summary.dtype)), -1)
        h = element_embedding + diagonal + self.summary(summary)
        if self.time is not None:
            time_embedding = _time_embedding(time, self.time_dim).to(h.dtype)
            h = h + self.time(time_embedding)[:, None]
        return self.norm(h) * mask[..., None].to(h.dtype)


@torch.no_grad()
def ligand_ring_membership(elements, covalent, mask):
    """Atoms incident to non-bridge edges of the metal-free covalent graph.

    Includes aromatic and nonaromatic, fused and spiro rings; excludes bridge
    chains between rings and cycles closed only by a metal. No XYZ is used.
    Prefer CPU collation; direct callers transfer once per chemistry encoding.
    """
    valid = (mask & ~_metal_mask(elements)).detach().cpu()
    edges = (covalent > 0).detach().cpu()
    result = torch.zeros_like(valid)
    for batch in range(len(valid)):
        adjacency = edges[batch] & edges[batch].T & valid[batch, :, None] & valid[batch, None, :]
        adjacency.fill_diagonal_(False)
        neighbors = [row.nonzero().flatten().tolist() for row in adjacency]
        discovery = [-1] * len(neighbors)
        low = [-1] * len(neighbors)
        bridges = set()
        clock = 0

        def visit(u, parent):
            nonlocal clock
            discovery[u] = low[u] = clock
            clock += 1
            for v in neighbors[u]:
                if v == parent:
                    continue
                if discovery[v] < 0:
                    visit(v, u)
                    low[u] = min(low[u], low[v])
                    if low[v] > discovery[u]:
                        bridges.add((min(u, v), max(u, v)))
                else:
                    low[u] = min(low[u], discovery[v])

        for u in range(len(neighbors)):
            if discovery[u] < 0:
                visit(u, -1)
        for u, adjacent in enumerate(neighbors):
            result[batch, u] = any((min(u, v), max(u, v)) not in bridges for v in adjacent)
    return result.to(elements.device)


@torch.no_grad()
def prepare_ligand_ring_shape_metadata(elements, covalent, mask):
    """Pack 4..7-atom ligand SymmSSSR rings and shared-atom solve components.

    This is a coordinate-independent CPU collation operation.  Ring topology
    uses only the metal-free, undirected covalent graph, including saturated
    rings; neither aromaticity labels nor reference coordinates are required.
    SymmSSSR retains symmetry-equivalent smallest rings rather than choosing
    an arbitrary cycle basis (for example, all six faces of cubane).

    All returned values are tensors, so existing pinned-memory / device-copy
    paths remain valid.  Ring atoms are padded to seven.  Shared-atom ring
    components are bucketed by atom count rounded up to seven and ring count
    rounded up to a power of two.  Bucket dimensions are encoded in dictionary
    keys, allowing the readout to dispatch without reading CUDA tensor values.
    Component atom and ring indices address flattened [batch, atom] and
    [batch, ring] arrays.  Padding always uses index zero plus an explicit mask.
    """
    if any(t.device.type != "cpu" for t in (elements, covalent, mask)):
        raise ValueError("prepare ligand ring shape metadata on CPU")
    if elements.ndim != 2 or mask.shape != elements.shape:
        raise ValueError("elements and mask must have shape [batch, atoms]")
    batch_size, n_atoms = elements.shape
    if covalent.shape != (batch_size, n_atoms, n_atoms):
        raise ValueError("covalent must have shape [batch, atoms, atoms]")
    import numpy as np
    from rdkit import Chem

    valid = (mask & (elements > 1) & ~_metal_mask(elements)).detach().numpy()
    edges = (covalent > 0).detach().numpy()
    batch_rings = []
    for batch in range(batch_size):
        adjacency = edges[batch] & edges[batch].T & valid[batch, :, None] & valid[batch, None, :]
        # Dummy carbons describe connectivity without valence sanitization.
        # Bond orders and the diagonal electron representation are deliberately
        # irrelevant to finding the smallest topological ligand cycles.
        molecule = Chem.RWMol()
        for _ in range(n_atoms):
            molecule.AddAtom(Chem.Atom(6))
        for i, j in zip(*np.where(np.triu(adjacency, 1))):
            molecule.AddBond(int(i), int(j), Chem.BondType.SINGLE)
        rings = sorted(
            {
                tuple(sorted(int(i) for i in ring))
                for ring in Chem.GetSymmSSSR(molecule.GetMol())
                if 4 <= len(ring) <= 7
            }
        )
        batch_rings.append(rings)

    n_rings = max(1, max(map(len, batch_rings), default=0))
    indices = torch.zeros((batch_size, n_rings, 7), dtype=torch.long)
    atom_mask = torch.zeros_like(indices, dtype=torch.bool)
    ring_mask = torch.zeros((batch_size, n_rings), dtype=torch.bool)
    buckets = {}
    for batch, rings in enumerate(batch_rings):
        parent = list(range(len(rings)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        owner = {}
        for ring_id, ring in enumerate(rings):
            indices[batch, ring_id, : len(ring)] = torch.tensor(ring)
            atom_mask[batch, ring_id, : len(ring)] = True
            ring_mask[batch, ring_id] = True
            for atom in ring:
                if atom in owner:
                    left, right = find(ring_id), find(owner[atom])
                    if left != right:
                        parent[max(left, right)] = min(left, right)
                else:
                    owner[atom] = ring_id
        components = {}
        for ring_id in range(len(rings)):
            components.setdefault(find(ring_id), []).append(ring_id)
        for ring_ids in components.values():
            atoms = sorted({atom for r in ring_ids for atom in rings[r]})
            local = {atom: i for i, atom in enumerate(atoms)}
            padded_atoms = 7 * math.ceil(len(atoms) / 7)
            padded_rings = 1 << (len(ring_ids) - 1).bit_length()
            buckets.setdefault((padded_atoms, padded_rings), []).append(
                (batch, atoms, ring_ids, [[local[i] for i in rings[r]] for r in ring_ids])
            )

    metadata = dict(
        ring_shape_index=indices,
        ring_shape_atom_mask=atom_mask,
        ring_shape_mask=ring_mask,
    )
    for (padded_atoms, padded_rings), entries in sorted(buckets.items()):
        count = len(entries)
        component_atoms = torch.zeros((count, padded_atoms), dtype=torch.long)
        component_atom_mask = torch.zeros_like(component_atoms, dtype=torch.bool)
        component_rings = torch.zeros((count, padded_rings), dtype=torch.long)
        component_ring_mask = torch.zeros_like(component_rings, dtype=torch.bool)
        component_local = torch.zeros((count, padded_rings, 7), dtype=torch.long)
        for component, (batch, atoms, ring_ids, local) in enumerate(entries):
            component_atoms[component, : len(atoms)] = torch.tensor(atoms) + batch * n_atoms
            component_atom_mask[component, : len(atoms)] = True
            component_rings[component, : len(ring_ids)] = torch.tensor(ring_ids) + batch * n_rings
            component_ring_mask[component, : len(ring_ids)] = True
            for ring, local_indices in enumerate(local):
                component_local[component, ring, : len(local_indices)] = torch.tensor(local_indices)
        suffix = f"{padded_atoms}_{padded_rings}"
        metadata[f"ring_shape_component_atoms_{suffix}"] = component_atoms
        metadata[f"ring_shape_component_atom_mask_{suffix}"] = component_atom_mask
        metadata[f"ring_shape_component_rings_{suffix}"] = component_rings
        metadata[f"ring_shape_component_ring_mask_{suffix}"] = component_ring_mask
        metadata[f"ring_shape_component_local_index_{suffix}"] = component_local
    return metadata
