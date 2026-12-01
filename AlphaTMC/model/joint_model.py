"""Joint categorical coordination / SO(3) effective-endpoint network.

Static A/B see masked chemistry only. Dynamic C sees q_t, x_t and pair time.
State/geometry pair gates and posterior expected embeddings connect the heads.
Probability embeddings never change the hard electron ledger or form a mean BE.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .chemical_encoder import (
    CoordinationDiscreteNetwork,
    CoordinationNetworkConfig,
    CoordinationConditioning,
)
from .blocks import AtomStack, PairBlock
from .primitives import _pair_mask, _rbf
from .geometry_decoder import AttentionPairEndpointDecoder
from .ring_readout import RingShapeEndpointReadout


@dataclass(frozen=True)
class CoordinationJointConfig(CoordinationNetworkConfig):
    node_dim: int = 320
    msg_dim: int = 192
    distance_pair_depth: int = 3
    geometric_decoder_layers: int = 3
    rbf_dim: int = 32
    cutoff: float = 12.0
    fusion_gate_hidden: int = 64
    ring_shape_readout: bool = True
    probability_embedding: bool = True
    gated_fusion: bool = True
    stage_c_ligand_metal_film: bool | None = None  # AlphaTMC1 uses False by default.
    shared_round_geometry: str | None = None  # AlphaTMC1: three tied refinement rounds (xt or updated).
    decoder_carry_pair: bool = False
    axiswise_coordinate_updates: bool = False
    coordinate_output: str = "endpoint"  # AlphaTMC1 can train a direct velocity output.


@dataclass(frozen=True)
class JointConditioning:
    chemistry: CoordinationConditioning
    ring_metadata: dict[str, torch.Tensor]
    assignment: torch.Tensor
    counts: torch.Tensor


class CoordinationJointEndpoint(CoordinationDiscreteNetwork):
    architecture_version = "masked_joint_probability_gates_v1"

    def __init__(self, config=None, vocabulary=None):
        cfg = config or CoordinationJointConfig()
        super().__init__(cfg, vocabulary)
        options = asdict(cfg)
        d, p = cfg.node_dim, cfg.pair_dim
        self.stage_c = AtomStack(options, cfg.dynamic_layers, dynamic=True)
        self.distance_input = nn.Linear(cfg.rbf_dim, p)
        self.distance_blocks = nn.ModuleList([PairBlock(options) for _ in range(cfg.distance_pair_depth)])
        self.distance_norm = nn.LayerNorm(p)
        self.state_pair_norm = nn.LayerNorm(p)
        self.fusion_gate = nn.Sequential(
            nn.Linear(4 * p, cfg.fusion_gate_hidden), nn.SiLU(), nn.Linear(cfg.fusion_gate_hidden, 2 * p)
        )
        nn.init.zeros_(self.fusion_gate[-1].weight)
        nn.init.zeros_(self.fusion_gate[-1].bias)
        self.posterior_pair_projection = nn.Linear(p, p, bias=False)
        self.geometric_decoder = AttentionPairEndpointDecoder(
            d,
            p,
            cfg.geometric_decoder_layers,
            rbf_dim=cfg.rbf_dim,
            cutoff=cfg.cutoff,
            heads=cfg.atom_attention_heads,
            attention_qk_norm=cfg.attention_qk_norm,
            axiswise=cfg.axiswise_coordinate_updates,
            carry_pair=cfg.decoder_carry_pair,
        )
        self.ring_readout = RingShapeEndpointReadout(d, p) if cfg.ring_shape_readout else None
        self.register_buffer("coordination_table", self.vocabulary.table())

    def encode_chemistry(self, *, ring_metadata=None, **inputs):
        c = super().encode_chemistry(**inputs)
        # Inference caches this immutable conditioning; training rebuilds it
        # every optimizer step so A/B retain their gradients.
        groups = int(c.atom_to_super.clamp_min(0).max()) + 1
        assignment = F.one_hot(c.atom_to_super.clamp_min(0), groups).to(c.node.dtype)
        assignment = assignment * c.atom_mask[..., None]
        counts = assignment.sum(1).clamp_min(1)
        if ring_metadata is None:
            if self.ring_readout is not None:
                raise ValueError("Provide ring metadata derived from masked chemistry on CPU")
            ring_metadata = {}
        return JointConditioning(c, ring_metadata, assignment, counts)

    def _state_features(self, conditioning, states):
        c = conditioning.chemistry
        b, n = states.shape
        rows = torch.arange(b, device=states.device)
        indices = torch.arange(n, device=states.device)[None]
        metal_rows = indices[:, :, None] == c.metal_index[:, None, None]
        metal_cols = indices[:, None, :] == c.metal_index[:, None, None]
        star_forward = metal_rows & c.candidate_mask[:, None, :]
        star_reverse = metal_cols & c.candidate_mask[:, :, None]
        state_pair = (
            self.state_forward(states)[:, None] * star_forward[..., None]
            + self.state_reverse(states)[:, :, None] * star_reverse[..., None]
        )
        tuples = self.coordination_table[states] * c.candidate_mask[..., None]
        # Homolytic electron bookkeeping is O(N); no dense reconstructed BE
        # is needed inside the network or a geometry integration step.
        diagonal = c.masked_be.diagonal(dim1=-2, dim2=-1) - tuples[..., 0]
        metal_diagonal = diagonal[rows, c.metal_index] - tuples[..., 0].sum(1)
        metal_selector = (~c.candidate_mask & c.atom_mask).to(diagonal.dtype)
        diagonal = diagonal + metal_selector * (metal_diagonal - diagonal[rows, c.metal_index])[:, None]
        status = (states == self.vocabulary.mask_id) & c.candidate_mask
        summary = torch.cat(
            (diagonal[..., None].float() / 32, tuples.float() / 3, status[..., None].float()), -1
        )
        metal_summary = torch.cat(
            (
                metal_diagonal[:, None].float() / 32,
                tuples.sum(1).float() / 32,
                status.sum(1, keepdim=True).float() / c.candidate_mask.sum(1, keepdim=True).clamp_min(1),
            ),
            -1,
        )
        summary = torch.where(metal_selector[..., None].bool(), metal_summary[:, None], summary)
        delta = self.state_node(summary.to(c.node.dtype)) * c.atom_mask[..., None]
        node = (c.node + delta) * c.atom_mask[..., None]
        pooled = torch.einsum("bns,bnd->bsd", conditioning.assignment, delta) / conditioning.counts[..., None]
        lifted = pooled.gather(1, c.atom_to_super.clamp_min(0)[..., None].expand(-1, -1, node.shape[-1]))
        ligand = (c.ligand_node + lifted) * c.atom_mask[..., None]
        metal = node[rows, c.metal_index][:, None].expand_as(node)
        return node, state_pair, ligand, metal, status, star_forward, star_reverse

    def dynamic_features(self, conditioning, states, coordinates, time):
        c = conditioning.chemistry
        if states.shape != c.atom_mask.shape or coordinates.shape != (*states.shape, 3):
            raise ValueError("Invalid joint state shapes")
        node, state_pair, ligand, metal, unresolved, sf, sr = self._state_features(conditioning, states)
        valid = _pair_mask(c.atom_mask)
        # FP32 invariant geometry; neural projections remain under BF16 AMP.
        with torch.autocast(device_type=coordinates.device.type, enabled=False):
            distance = (coordinates.float()[:, :, None] - coordinates.float()[:, None]).norm(dim=-1)
            radial = _rbf(distance, self.config.rbf_dim, self.config.cutoff)
        geometry = self.distance_input(radial.to(c.node.dtype)) * valid[..., None]
        for block in self.distance_blocks:
            geometry = block(geometry, valid)
        geometry = self.distance_norm(geometry) * valid[..., None]
        state_pair = self.state_pair_norm(state_pair) * (sf | sr)[..., None]
        phase = 2 * math.pi * time.float().reshape(-1, 1) * self.pair_time_frequencies.float()[None]
        temporal = self.pair_time_projection(torch.cat((phase.sin(), phase.cos()), -1).to(c.node.dtype))
        if self.config.gated_fusion:
            gate_inputs = torch.cat(
                (c.pair, state_pair, geometry, temporal[:, None, None].expand_as(geometry)), -1
            )
            state_gate, geometry_gate = self.fusion_gate(gate_inputs).sigmoid().chunk(2, -1)
            pair = c.pair + state_gate * state_pair + geometry_gate * geometry
        else:
            state_gate = geometry_gate = torch.ones_like(geometry)
            pair = c.pair + state_pair + geometry
        pair = (self.dynamic_pair_norm(pair) + temporal[:, None, None]) * valid[..., None]
        rows = torch.arange(len(states), device=states.device)
        metal_x = coordinates[rows, c.metal_index]
        metal_distance = (coordinates - metal_x[:, None]).float().norm(dim=-1, keepdim=True).to(c.node.dtype)
        h, pair = self.stage_c(
            node, pair, c.atom_mask, distance=distance, condition=(ligand, metal, metal_distance)
        )
        metal_node = h[rows, c.metal_index][:, None].expand_as(h)
        logits = self.readout(
            torch.cat((pair[rows, c.metal_index], pair[rows, :, c.metal_index], metal_node, h, ligand), -1)
        )
        logits = logits * c.candidate_mask[..., None]
        return h, pair, logits, unresolved, sf, sr, state_gate, geometry_gate

    def posterior_embedding(self, logits, unresolved, star_forward, star_reverse):
        # Distribution over categories -> learned features, never a mean BE.
        probabilities = logits.float().softmax(-1)
        forward = (
            probabilities.to(self.state_forward.weight.dtype)
            @ self.state_forward.weight[: self.vocabulary.mask_id]
        )
        reverse = (
            probabilities.to(self.state_reverse.weight.dtype)
            @ self.state_reverse.weight[: self.vocabulary.mask_id]
        )
        update = (
            forward[:, None] * star_forward[..., None] * unresolved[:, None, :, None]
            + reverse[:, :, None] * star_reverse[..., None] * unresolved[:, :, None, None]
        )
        return self.posterior_pair_projection(update), probabilities

    def forward_with_conditioning(
        self, conditioning, states, coordinates, time, *, return_endpoint=True, return_aux=False
    ):
        c = conditioning.chemistry
        h, pair, logits, unresolved, sf, sr, sg, gg = self.dynamic_features(
            conditioning, states, coordinates, time
        )
        result = {"logits": logits}
        if return_endpoint:
            if self.config.probability_embedding:
                belief, probabilities = self.posterior_embedding(logits, unresolved, sf, sr)
                decoder_pair = (pair + belief) * _pair_mask(c.atom_mask)[..., None]
            else:
                decoder_pair = pair
                probabilities = logits.float().softmax(-1)
            endpoint = self.geometric_decoder(h, decoder_pair, coordinates, c.atom_mask)
            if self.ring_readout is not None:
                endpoint = self.ring_readout(
                    endpoint,
                    coordinates,
                    c.node,
                    h,
                    decoder_pair,
                    time,
                    c.atom_mask,
                    conditioning.ring_metadata,
                )
            result["endpoint"] = endpoint
        if return_aux:
            result.update(node=h, pair=pair, state_gate=sg, geometry_gate=gg, unresolved=unresolved)
            if return_endpoint:
                result.update(probabilities=probabilities, decoder_pair=decoder_pair)
        return result

    def forward(self, inputs, states, coordinates, time, *, ring_metadata=None, return_aux=False):
        cache = self.encode_chemistry(**inputs, ring_metadata=ring_metadata)
        return self.forward_with_conditioning(cache, states, coordinates, time, return_aux=return_aux)
