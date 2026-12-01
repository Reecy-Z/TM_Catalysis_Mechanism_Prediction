"""Integer jump flow: current graph trunk queries independent reactant memory.

The bridge, complete-unit action domains, probability heads, rate head and
Poisson loss are inherited unchanged. R never supplies dynamic edges or an
additive pair base. Current chemical message passing is local, but the action
readout remains dense, including disconnected components and absent bonds.
"""

from dataclasses import asdict
import math

import torch
from torch import nn

from AlphaTMC.model.attention_numerics import normalized_qk_logits
from .basic_unit_jump_flow import BasicUnitJumpFlow
from .conservative_graph_flow import GraphDynamicStack
from .tmc_be_hierarchical_flow import _pair_mask


def current_message_mask(current, atom_mask):
    """Undirected support, with ordered D features retained in the pair tensor."""
    c, direction = current["covalent"], current["directional"]
    valid = _pair_mask(atom_mask)
    return ((c > 0) | (direction > 0) | (direction.transpose(1, 2) > 0)) & valid


class ReactantMemoryAttention(nn.Module):
    """Q from current nodes; K/V exclusively from immutable R node memory.

    Atom mapping is already known. A per-head identity bias exposes matching
    atom identity without a non-equivariant atom-index positional embedding.
    The memory is read-only, but receives gradients through cross attention.
    """

    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.width = heads, dim // heads
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)
        self.mapping_bias = nn.Parameter(torch.ones(heads))
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, h, memory, mask):
        b, n, d = h.shape
        normalized_memory = self.memory_norm(memory)
        q = self.query(self.query_norm(h)).reshape(b, n, self.heads, self.width)
        k = self.key(normalized_memory).reshape(b, n, self.heads, self.width)
        v = self.value(normalized_memory).reshape(b, n, self.heads, self.width)
        logits = normalized_qk_logits(q, k)
        with torch.autocast(device_type=h.device.type, enabled=False):
            identity = torch.eye(n, dtype=logits.dtype, device=h.device)
            logits = logits + identity[None, :, :, None] * self.mapping_bias.float()
            weights = logits.masked_fill(~mask[:, None, :, None], -torch.inf).softmax(2)
            context = torch.einsum("bijh,bjhc->bihc", weights, v.float()).reshape(b, n, d)
        return self.output_norm(h + self.output(context.to(h.dtype))) * mask[..., None]


class CurrentGraphDynamicStack(GraphDynamicStack):
    def __init__(self, cfg, depth):
        super().__init__(cfg, depth)
        self.memory_attention = nn.ModuleList(
            [ReactantMemoryAttention(cfg["node_dim"], cfg["atom_attention_heads"]) for _ in range(depth)]
        )

    def forward(
        self,
        h,
        pair,
        mask,
        *,
        condition=None,
        memory,
        chemical_edges,
        unit_state=None,
        source_geometry=None,
        geometry_known=None,
        block_index=None,
    ):
        valid = _pair_mask(mask)
        context = torch.cat(condition, -1) if self.conditioners is not None else None
        # Self messages make isolated atoms well-defined; they do not invent a
        # chemical bond. Triangle operands use chemical edges only.
        self_edges = torch.eye(mask.shape[1], device=mask.device, dtype=torch.bool)[None]
        attention_edges = chemical_edges | (self_edges & mask[:, :, None] & mask[:, None, :])
        indices = range(len(self.blocks)) if block_index is None else (block_index,)
        for i in indices:
            block, update = self.blocks[i], self.node_pair[i]
            attention, cross = self.attention[i], self.memory_attention[i]
            if source_geometry is not None:
                pair = self.geometry_readers[i](pair, source_geometry, geometry_known, valid)
            if unit_state is not None:
                # A separate v12 actor installs these blocks. The legacy graph
                # flow and v11 actor take the original path without any change.
                h, unit_state = self.unit_blocks[i](h, pair, unit_state)
            if context is not None:
                gamma, beta = self.conditioners[i](context).chunk(2, -1)
                h = (1 + gamma.tanh()) * h + beta
            h = h * mask[..., None]
            pair = pair + update(h, valid)
            pair = pair + block.outgoing(pair, chemical_edges)
            pair = pair + block.incoming(pair, chemical_edges)
            # Keep nonbond pair representations available to the action heads.
            pair = (pair + block.transition(pair, valid)) * valid[..., None]
            h = attention(h, pair, attention_edges, mask)
            h = cross(h, memory, mask)
        return (h, pair, unit_state) if unit_state is not None else (h, pair)


class CurrentGraphUnitJumpFlow(BasicUnitJumpFlow):
    architecture_version = "basic_unit_jump_current_graph_reactant_memory_no_ring_a3_b3_c6_v2"
    use_ring_features = False
    use_stage_b_pair = False

    def __init__(self, config=None):
        super().__init__(config)
        d = self.config.node_dim
        self.atom_summary = nn.Linear(5, d)
        self.super_summary = nn.Sequential(nn.Linear(7, d), nn.SiLU(), nn.Linear(d, d))
        self.state_node = nn.Sequential(nn.Linear(7, d), nn.SiLU(), nn.Linear(d, d))
        # No legacy cache.pair + gate * current_pair path remains.
        del self.fusion_gate
        if not self.use_stage_b_pair:
            del self.broadcast_pair
            del self.static_pair_norm
        self.stage_c = CurrentGraphDynamicStack(asdict(self.config), self.config.dynamic_layers)
        for attention in self.stage_c.attention:
            attention.factorized_pair_linear = True

    def encode_chemistry(self, **inputs):
        return super().encode_chemistry(**inputs, return_pair=self.use_stage_b_pair)

    def current_initial_features(self, cache, current, time, *, topology):
        mask, valid = cache.atom_mask, _pair_mask(cache.atom_mask)
        c, diagonal, direction = (current[k] for k in ("covalent", "diagonal", "directional"))
        summary = torch.stack(
            (
                diagonal.float() / 32,
                torch.log1p(diagonal.float()),
                c.sum(2).float() / 8,
                (c > 0).sum(2).float() / 8,
                direction.sum(2).float() / 8,
                direction.sum(1).float() / 8,
                (diagonal + c.sum(2)).float() / 32,
            ),
            -1,
        )
        # Only graph-invariant metadata is read from source inputs here.
        inputs = cache.inputs
        h = self.element_embedding(inputs["elements"]) + self.state_node(summary)
        h = h + self.charge_projection(inputs["total_charge"].float()[:, None, None] / 16)
        h = self.atom_norm(h + self.task_embedding(inputs["task_id"])[:, None])
        pair = self.state_pair(torch.cat(self._relation_embeddings(c, direction), -1))
        b, n = mask.shape
        atom_resources = torch.zeros((b, n, 2), device=mask.device)
        pair_resources = torch.zeros((b, n, n, 3), device=mask.device)
        for row, domain in enumerate(current["unit_domains"]):
            k = domain["pair_mask"].shape[0]
            atom_resources[row, :k] = domain["atom_resources"].float() / 8
            pair_resources[row, :k, :k] = domain["pair_resources"].float() / 4
        h = (h + self.unit_node_encoder(atom_resources)) * mask[..., None]
        pair = pair + self.unit_pair_encoder(pair_resources)
        phase = 2 * math.pi * time.float().reshape(-1, 1) * self.pair_time_frequencies.float()[None]
        temporal = self.pair_time_projection(torch.cat((phase.sin(), phase.cos()), -1))
        pair = (self.dynamic_pair_norm(pair) + temporal[:, None, None]) * valid[..., None]
        return h, pair

    def features_for_actions(self, cache, current, time, *, topology):
        h, pair = self.current_initial_features(cache, current, time, topology=topology)
        assignment = topology["assignment"].to(h.dtype)
        counts = topology["counts"].to(h.dtype)
        pooled = torch.einsum("bns,bnd->bsd", assignment, h) / counts[..., None]
        ligand = self._lift_nodes(pooled, assignment)
        rows = torch.arange(len(h), device=h.device)
        metal = h[rows, cache.metal_index][:, None].expand_as(h)
        return self.stage_c(
            h,
            pair,
            cache.atom_mask,
            condition=(ligand, metal),
            memory=cache.node,
            chemical_edges=current_message_mask(current, cache.atom_mask),
        )

    # Also keep the public dynamic_features API on the new conditioning path.
    dynamic_features = features_for_actions


def basic_jump_model_class(architecture_version):
    for cls in (BasicUnitJumpFlow, CurrentGraphUnitJumpFlow):
        if cls.architecture_version == architecture_version:
            return cls
    raise ValueError(f"Unsupported basic jump architecture: {architecture_version}")
