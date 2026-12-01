"""Typed, electron-conserving chemical edit rates jointly with SO(3) endpoints.

The immutable A/B condition is SOURCE chemistry. C sees the CURRENT integer
state, current geometry, and pair-only time. Targets never enter the encoder.
The same five edit channels support denoising and real reaction pairs:
cov-minus, cov-plus, electron-transfer, direction-minus, direction-plus.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .static_chemical_endpoint import AtomStack, PairBlock
from .tmc_be_hierarchical_flow import _pair_mask, _rbf
from .geometric_endpoint_decoder import AttentionPairEndpointDecoder
from .ring_shape_endpoint import RingShapeEndpointReadout


ACTION_CHANNELS = (
    "covalent_decrease",
    "covalent_increase",
    "transfer",
    "directional_decrease",
    "directional_increase",
)


@dataclass(frozen=True)
class ConservativeJointConfig:
    node_dim: int = 320
    pair_dim: int = 128
    msg_dim: int = 192
    triangle_dim: int = 24
    atom_attention_heads: int = 8
    atom_layers: int = 3
    ligand_layers: int = 3
    dynamic_layers: int = 6
    distance_pair_depth: int = 3
    geometric_decoder_layers: int = 3
    rbf_dim: int = 32
    cutoff: float = 12.0
    attention_qk_norm: bool = True
    ring_shape_readout: bool = True
    probability_embedding: bool = True
    gated_fusion: bool = True
    max_covalent: int = 3
    max_directional: int = 8
    task_count: int = 2


@dataclass(frozen=True)
class EditConditioning:
    node: torch.Tensor
    pair: torch.Tensor | None
    atom_mask: torch.Tensor
    metal_index: torch.Tensor
    inputs: dict[str, torch.Tensor]
    stage_b_readout: dict[str, torch.Tensor] | None = None

    def select_rows(self, indices):
        return EditConditioning(
            self.node[indices],
            None if self.pair is None else self.pair[indices],
            self.atom_mask[indices],
            self.metal_index[indices],
            {k: v[indices] for k, v in self.inputs.items()},
            None
            if self.stage_b_readout is None
            else {k: v[indices] for k, v in self.stage_b_readout.items()},
        )


def edit_action_mask(current, atom_mask, *, max_covalent=3, max_directional=8):
    """Exact local legality matching conservative_edits; no hidden GT caps.

    Covalent pairs occur once (i<j); transfer and directional pairs are ordered.
    A direction need not consume a free diagonal pair: eta/sigma donations may
    be represented by shared-bond rather than diagonal electrons.
    """
    c, d, direction = (current[k] for k in ("covalent", "diagonal", "directional"))
    n = atom_mask.shape[1]
    valid = _pair_mask(atom_mask)
    upper = torch.ones((n, n), device=c.device, dtype=torch.bool).triu(1)
    no_direction = (direction == 0) & (direction.transpose(1, 2) == 0)
    return torch.stack(
        (
            valid & upper & (c > 0),
            valid & upper & (c < max_covalent) & no_direction & (d[:, :, None] >= 1) & (d[:, None, :] >= 1),
            valid & (d[:, :, None] >= 1),
            valid & (c == 0) & (direction > 0),
            valid & (c == 0) & (direction < max_directional),
        ),
        -1,
    )


class ConservativeJointEndpoint(nn.Module):
    architecture_version = "conservative_edit_joint_endpoint_v1"

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ConservativeJointConfig()
        cfg = asdict(self.config)
        d, p = cfg["node_dim"], cfg["pair_dim"]
        if (
            d % cfg["atom_attention_heads"]
            or min(
                cfg[k]
                for k in (
                    "atom_layers",
                    "ligand_layers",
                    "dynamic_layers",
                    "distance_pair_depth",
                    "geometric_decoder_layers",
                )
            )
            < 1
        ):
            raise ValueError("Invalid network widths/depths")
        if cfg["max_covalent"] != 3 or cfg["max_directional"] < 1:
            raise ValueError("Expected covalent orders 0..3 and positive directional limit")
        self.element_embedding = nn.Embedding(119, d, padding_idx=0)
        # Continuous diagonal/directional encoders avoid a task-specific class
        # vocabulary or clipping when ionic states appear in reaction training.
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
        self.distance_input = nn.Linear(cfg["rbf_dim"], p)
        self.distance_blocks = nn.ModuleList([PairBlock(cfg) for _ in range(cfg["distance_pair_depth"])])
        self.distance_norm = nn.LayerNorm(p)
        self.register_buffer("pair_time_frequencies", torch.randn(128))
        self.pair_time_projection = nn.Linear(256, p)
        self.fusion_gate = nn.Sequential(nn.Linear(4 * p, p), nn.SiLU(), nn.Linear(p, 2 * p))
        nn.init.zeros_(self.fusion_gate[-1].weight)
        nn.init.zeros_(self.fusion_gate[-1].bias)
        self.dynamic_pair_norm = nn.LayerNorm(p)
        self.stage_c = AtomStack(cfg, cfg["dynamic_layers"], dynamic=True)
        self.edit_head = nn.Sequential(
            nn.LayerNorm(2 * d + 2 * p), nn.Linear(2 * d + 2 * p, d), nn.SiLU(), nn.Linear(d, 5)
        )
        self.rate_head = nn.Sequential(nn.LayerNorm(d + p), nn.Linear(d + p, d), nn.SiLU(), nn.Linear(d, 1))
        self.edit_embedding = nn.Parameter(torch.randn(5, p) / math.sqrt(p))
        self.reverse_edit_projection = nn.Linear(p, p, bias=False)
        self.posterior_pair_projection = nn.Linear(p, p, bias=False)
        self.rate_embedding = nn.Linear(1, p, bias=False)
        self.geometric_decoder = AttentionPairEndpointDecoder(
            d,
            p,
            cfg["geometric_decoder_layers"],
            rbf_dim=cfg["rbf_dim"],
            cutoff=cfg["cutoff"],
            heads=cfg["atom_attention_heads"],
            attention_qk_norm=cfg["attention_qk_norm"],
        )
        self.ring_readout = RingShapeEndpointReadout(d, p) if cfg["ring_shape_readout"] else None
        self.set_execution_optimization(True)

    def set_execution_optimization(self, enabled=True):
        """Kernel policy only: architecture and all state_dict keys unchanged."""
        for stack in (self.stage_a, self.stage_b, self.stage_c):
            for attention in stack.attention:
                attention.factorized_pair_linear = bool(enabled)
        for layer in self.geometric_decoder.layers:
            layer.factorized_pair_linear = bool(enabled)
        return self

    @staticmethod
    def _direction_features(values):
        values = values.float()
        return torch.stack((values / 8, torch.log1p(values)), -1)

    def _relation_embeddings(self, covalent, directional):
        c = self.covalent_embedding(covalent.long())
        forward = self.direction_encoder(self._direction_features(directional))
        reverse = self.direction_encoder(self._direction_features(directional.transpose(1, 2)))
        return c, forward, reverse

    @staticmethod
    def _assignment(atom_to_super, mask, dtype):
        ids = atom_to_super.clamp_min(0)
        count = int(ids.max().item()) + 1
        assignment = F.one_hot(ids, count).to(dtype) * mask[..., None]
        counts = assignment.sum(1)
        return assignment, counts.clamp_min(1), counts > 0

    @staticmethod
    def _lift_nodes(values, assignment):
        return torch.einsum("bns,bsd->bnd", assignment, values)

    def encode_chemistry(
        self,
        *,
        elements,
        source_covalent,
        source_diagonal,
        source_directional,
        atom_mask,
        metal_index,
        total_charge,
        task_id,
        atom_to_super,
        atom_in_ring,
        source_topology=None,
        return_pair=True,
        capture_stage_b=False,
    ):
        """SOURCE-only static cache; no target matrix/XYZ/CBC/OS accepted."""
        b, n = elements.shape
        if (
            source_covalent.shape != (b, n, n)
            or source_directional.shape != (b, n, n)
            or source_diagonal.shape != (b, n)
            or atom_mask.shape != (b, n)
        ):
            raise ValueError("Invalid typed source shapes")
        valid = _pair_mask(atom_mask)
        c, diagonal, direction = source_covalent, source_diagonal, source_directional
        metal = torch.arange(n, device=elements.device)[None] == metal_index[:, None]
        use_rings = getattr(self, "use_ring_features", True)
        if hasattr(self, "reactant_embedder"):
            from AlphaTMC.model.primitives import decompose_tmc_be

            complete_be = c + direction + torch.diag_embed(diagonal)
            maximum = self.reactant_embedder.atom_encoder.max_be_value
            if not torch.equal(complete_be, complete_be.round()) or (complete_be > maximum).any():
                raise ValueError(f"AlphaTMC Stage A requires integer TMC-BE entries in [0, {maximum}]")
            if getattr(self, "explicit_counted_channels", False):
                from AlphaTMC.model.primitives import TMCBEChannels

                channels = TMCBEChannels(
                    diagonal.float(), c.float(), direction.float(), direction.transpose(1, 2).float()
                )
            else:
                channels = decompose_tmc_be(complete_be.float(), atom_mask)
            h, pair = self.reactant_embedder.embed_atom_pairs(
                elements, channels, atom_mask, metal & atom_mask, atom_in_ring, total_charge
            )
        else:
            summary_values = [
                (c > 0).sum(2).float() / 8,
                c.sum(2).float() / 8,
                direction.sum(2).float() / 8,
                direction.sum(1).float() / 8,
                diagonal.float() / 32,
            ]
            if use_rings:
                summary_values.append(atom_in_ring.float())
            summary = torch.stack(summary_values, -1)
            diag = torch.stack((diagonal.float() / 32, torch.log1p(diagonal.float()), metal.float()), -1)
            h = self.element_embedding(elements) + self.diagonal_encoder(diag) + self.atom_summary(summary)
            h = h + self.charge_projection(total_charge.float()[:, None, None] / 16)
            h = self.atom_norm(h + self.task_embedding(task_id)[:, None]) * atom_mask[..., None]
            ce, de, re = self._relation_embeddings(c, direction)
            pair = self.chem_pair(
                torch.cat(
                    (
                        self.chem_left(h)[:, :, None].expand(-1, -1, n, -1),
                        self.chem_right(h)[:, None].expand(-1, n, -1, -1),
                        ce,
                        de,
                        re,
                    ),
                    -1,
                )
            )
            pair = pair * valid[..., None]
        h, pair = self.stage_a(h, pair, atom_mask)
        if source_topology is not None:
            assignment = source_topology["assignment"].to(h.dtype)
            counts = source_topology["counts"].to(h.dtype)
            super_mask = source_topology["super_mask"]
        else:
            assignment, counts, super_mask = self._assignment(atom_to_super, atom_mask, h.dtype)
        super_node = torch.einsum("bns,bnd->bsd", assignment, h) / counts[..., None]
        descriptor_values = [
            torch.ones_like(diagonal),
            diagonal.float() / 32,
            elements.float() / 100,
            c.sum(2).float() / 8,
            (c > 0).sum(2).float() / 8,
            (c > 1).sum(2).float() / 8,
        ]
        if use_rings:
            descriptor_values.append(atom_in_ring.float())
        descriptors = torch.stack(descriptor_values + [metal.float()], -1).to(h.dtype)
        super_node = super_node + self.super_summary(torch.einsum("bns,bnf->bsf", assignment, descriptors))
        super_pair = torch.einsum("bns,bntp,btu->bsup", assignment, pair, assignment)
        super_pair = self.super_pair_projection(
            super_pair / (counts[:, :, None, None] * counts[:, None, :, None])
        )
        super_node, super_pair = self.stage_b(super_node, super_pair, super_mask)
        stage_b_readout = None
        if capture_stage_b:
            rows = torch.arange(b, device=h.device)
            metal_super = atom_to_super[rows, metal_index]
            group_mask = super_mask.clone()
            group_mask[rows, metal_super] = False
            stage_b_readout = dict(
                node=super_node,
                mask=group_mask,
                metal_node=super_node[rows, metal_super],
                # Preserve both ordered relations; never symmetrize donation.
                relation=torch.cat((super_pair[rows, metal_super], super_pair[rows, :, metal_super]), -1),
            )
        lifted_node = self._lift_nodes(super_node, assignment)
        h = self.static_node_norm(h + self.broadcast_node(lifted_node)) * atom_mask[..., None]
        if return_pair:
            lifted_pair = torch.einsum("bns,bsup,btu->bntp", assignment, super_pair, assignment)
            pair = self.static_pair_norm(pair + self.broadcast_pair(lifted_pair)) * valid[..., None]
        else:
            # Node-only R memory does not expose a source pair residual.
            pair = None
        safe = dict(
            elements=elements,
            source_covalent=c,
            source_diagonal=diagonal,
            source_directional=direction,
            atom_mask=atom_mask,
            metal_index=metal_index,
            total_charge=total_charge,
            task_id=task_id,
            atom_to_super=atom_to_super,
            atom_in_ring=atom_in_ring,
        )
        return EditConditioning(h, pair, atom_mask, metal_index, safe, stage_b_readout)
