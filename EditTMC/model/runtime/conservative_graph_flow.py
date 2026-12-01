"""Source-conditioned integer edit flow, with no coordinate input or modules.

The source encoder is shared verbatim with the joint model. Dynamic C uses
chemical pair attention and source/current component identity, never distance.
"""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .conservative_joint_endpoint import ConservativeJointEndpoint, edit_action_mask
from .static_chemical_endpoint import AtomStack
from .tmc_be_hierarchical_flow import _pair_mask


@dataclass(frozen=True)
class ConservativeGraphConfig:
    node_dim: int = 320
    pair_dim: int = 128
    msg_dim: int = 192
    triangle_dim: int = 24
    atom_attention_heads: int = 8
    atom_layers: int = 3
    ligand_layers: int = 3
    dynamic_layers: int = 6
    attention_qk_norm: bool = True
    gated_fusion: bool = True
    max_covalent: int = 3
    max_directional: int = 8
    task_count: int = 2
    edittmc_stage_a: str = "alphatmc"
    edittmc_stage_c_film: bool = False
    edittmc_edit_difference: bool = True
    edittmc_carry_gate: bool = True
    edittmc_compact_edit_kinds: bool = True
    edittmc_ring_context: bool = True


class GraphDynamicStack(AtomStack):
    def __init__(self, cfg, depth):
        super().__init__(cfg, depth, dynamic=False)
        d = cfg["node_dim"]
        self.conditioners = nn.ModuleList(
            [nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 2 * d)) for _ in range(depth)]
        )

    def forward(self, h, pair, mask, *, condition):
        valid = _pair_mask(mask)
        context = torch.cat(condition, -1)
        for i, (block, update, attention) in enumerate(zip(self.blocks, self.node_pair, self.attention)):
            gamma, beta = self.conditioners[i](context).chunk(2, -1)
            h = ((1 + gamma.tanh()) * h + beta) * mask[..., None]
            pair = block(pair + update(h, valid), valid)
            h = attention(h, pair, valid, mask)
        return h, pair


class ConservativeGraphFlow(nn.Module):
    architecture_version = "conservative_graph_only_a3_b3_c6_v1"
    # These methods accept only the explicitly whitelisted SOURCE graph.
    _direction_features = staticmethod(ConservativeJointEndpoint._direction_features)
    _relation_embeddings = ConservativeJointEndpoint._relation_embeddings
    _assignment = staticmethod(ConservativeJointEndpoint._assignment)
    _lift_nodes = staticmethod(ConservativeJointEndpoint._lift_nodes)
    encode_chemistry = ConservativeJointEndpoint.encode_chemistry

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ConservativeGraphConfig()
        cfg = asdict(self.config)
        d, p = cfg["node_dim"], cfg["pair_dim"]
        if (
            d % cfg["atom_attention_heads"]
            or min(cfg[k] for k in ("atom_layers", "ligand_layers", "dynamic_layers")) < 1
        ):
            raise ValueError("Invalid graph network widths/depths")
        self.element_embedding = nn.Embedding(119, d, padding_idx=0)
        self.diagonal_encoder = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.atom_summary = nn.Linear(6, d)
        self.charge_projection = nn.Linear(1, d, bias=False)
        self.task_embedding = nn.Embedding(cfg["task_count"], d)
        self.atom_norm = nn.LayerNorm(d)
        self.chem_left, self.chem_right = nn.Linear(d, 32), nn.Linear(d, 32)
        self.covalent_embedding = nn.Embedding(4, 16)
        self.direction_encoder = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16))
        self.chem_pair = nn.Sequential(nn.Linear(112, p), nn.SiLU(), nn.Linear(p, p))
        self.stage_a = AtomStack(cfg, cfg["atom_layers"])
        self.super_summary = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d))
        self.super_pair_projection = nn.Linear(p, p)
        self.stage_b = AtomStack(cfg, cfg["ligand_layers"])
        self.broadcast_node, self.broadcast_pair = nn.Linear(d, d), nn.Linear(p, p)
        self.static_node_norm, self.static_pair_norm = nn.LayerNorm(d), nn.LayerNorm(p)
        self.state_node = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d))
        self.state_pair = nn.Sequential(nn.Linear(48, p), nn.SiLU(), nn.Linear(p, p))
        self.register_buffer("pair_time_frequencies", torch.randn(128))
        self.pair_time_projection = nn.Linear(256, p)
        self.fusion_gate = (
            nn.Sequential(nn.Linear(3 * p, p), nn.SiLU(), nn.Linear(p, p)) if cfg["gated_fusion"] else None
        )
        if self.fusion_gate is not None:
            nn.init.zeros_(self.fusion_gate[-1].weight)
            nn.init.zeros_(self.fusion_gate[-1].bias)
        self.dynamic_pair_norm = nn.LayerNorm(p)
        self.stage_c = GraphDynamicStack(cfg, cfg["dynamic_layers"])
        self.edit_head = nn.Sequential(
            nn.LayerNorm(2 * d + 2 * p), nn.Linear(2 * d + 2 * p, d), nn.SiLU(), nn.Linear(d, 5)
        )
        self.rate_head = nn.Sequential(nn.LayerNorm(d + p), nn.Linear(d + p, d), nn.SiLU(), nn.Linear(d, 1))
        for stack in (self.stage_a, self.stage_b, self.stage_c):
            for attention in stack.attention:
                attention.factorized_pair_linear = True

    def dynamic_features(self, cache, current, time, *, topology):
        mask, valid = cache.atom_mask, _pair_mask(cache.atom_mask)
        c, diagonal, direction = (current[k] for k in ("covalent", "diagonal", "directional"))
        rings = topology["atom_in_ring"]
        summary = torch.stack(
            (
                diagonal.float() / 32,
                torch.log1p(diagonal.float()),
                c.sum(2).float() / 8,
                (c > 0).sum(2).float() / 8,
                direction.sum(2).float() / 8,
                direction.sum(1).float() / 8,
                rings.float(),
                (diagonal + c.sum(2)).float() / 32,
            ),
            -1,
        )
        node = (cache.node + self.state_node(summary)) * mask[..., None]
        state_pair = (
            self.state_pair(torch.cat(self._relation_embeddings(c, direction), -1)) * valid[..., None]
        )
        phase = 2 * math.pi * time.float().reshape(-1, 1) * self.pair_time_frequencies.float()[None]
        temporal = self.pair_time_projection(torch.cat((phase.sin(), phase.cos()), -1))
        gate = (
            self.fusion_gate(
                torch.cat((cache.pair, state_pair, temporal[:, None, None].expand_as(state_pair)), -1)
            ).sigmoid()
            if self.fusion_gate is not None
            else 1.0
        )
        pair = (self.dynamic_pair_norm(cache.pair + gate * state_pair) + temporal[:, None, None]) * valid[
            ..., None
        ]
        assignment = topology["assignment"].to(node.dtype)
        counts = topology["counts"].to(node.dtype)
        pooled = torch.einsum("bns,bnd->bsd", assignment, node) / counts[..., None]
        ligand = self._lift_nodes(pooled, assignment)
        rows = torch.arange(len(mask), device=mask.device)
        metal_node = node[rows, cache.metal_index][:, None].expand_as(node)
        h, pair = self.stage_c(node, pair, mask, condition=(ligand, metal_node))
        return h, pair

    def forward_with_conditioning(self, cache, current, time, *, topology, return_aux=False):
        mask, valid = cache.atom_mask, _pair_mask(cache.atom_mask)
        h, pair = self.dynamic_features(cache, current, time, topology=topology)
        n = mask.shape[1]
        scores = self.edit_head(
            torch.cat(
                (
                    h[:, :, None].expand(-1, -1, n, -1),
                    h[:, None].expand(-1, n, -1, -1),
                    pair,
                    pair.transpose(1, 2),
                ),
                -1,
            )
        ).float()
        scores = torch.cat((0.5 * (scores[..., :2] + scores.transpose(1, 2)[..., :2]), scores[..., 2:]), -1)
        legal = edit_action_mask(
            current, mask, max_covalent=self.config.max_covalent, max_directional=self.config.max_directional
        )
        has_action = legal.flatten(1).any(1)
        safe = torch.where(
            has_action[:, None, None, None], scores.masked_fill(~legal, -torch.inf), torch.zeros_like(scores)
        )
        logp = F.log_softmax(safe.flatten(1), -1).reshape_as(scores)
        probabilities = logp.exp() * legal
        node_pool = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        pair_pool = (pair * valid[..., None]).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)[:, None]
        rate = (
            F.softplus(self.rate_head(torch.cat((node_pool, pair_pool), -1)).float().squeeze(-1)) * has_action
        )
        result = dict(
            total_rate=rate,
            action_probabilities=probabilities,
            log_action_probabilities=logp,
            action_mask=legal,
        )
        if return_aux:
            result.update(node=h, pair=pair, current_ring_membership=topology["atom_in_ring"])
        return result

    def forward(self, inputs, current, time, *, topology, source_topology=None, return_aux=False):
        cache = self.encode_chemistry(**inputs, source_topology=source_topology)
        return self.forward_with_conditioning(cache, current, time, topology=topology, return_aux=return_aux)
