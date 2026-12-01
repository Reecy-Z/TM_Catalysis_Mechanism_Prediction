"""Shared atom-pair layers and ligand-ring features."""

import torch
from torch import nn
from torch.nn import functional as F

_TRANSITION_METAL_Z = tuple(range(21, 31)) + tuple(range(39, 49)) + tuple(range(72, 81))


def _pair_mask(mask: torch.Tensor) -> torch.Tensor:
    n = mask.shape[1]
    eye = torch.eye(n, dtype=torch.bool, device=mask.device)[None]
    return mask[:, :, None] & mask[:, None, :] & ~eye


def _rbf(distance: torch.Tensor, dim: int, cutoff: float) -> torch.Tensor:
    centers = torch.linspace(0.0, cutoff, dim, device=distance.device, dtype=distance.dtype)
    width = cutoff / max(dim, 1)
    return torch.exp(-(((distance[..., None] - centers) / width) ** 2))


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
