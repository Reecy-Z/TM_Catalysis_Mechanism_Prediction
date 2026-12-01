"""AlphaTMC 1: full chemistry in static A/B, with coordinate-only output.

Ligand membership uses the metal-free covalent graph. Stage B combines learned
atom-pair pooling with explicit directed chemical superedges and attention.
No coordination categories, classification head or posterior feedback is used.
"""

from dataclasses import dataclass, replace
import math
import torch
from torch import nn
from torch.nn import functional as F
from AlphaTMC.model.runtime.learned_prior_fm import center_masked
from .joint_model import CoordinationJointConfig, CoordinationJointEndpoint, JointConditioning
from .primitives import decompose_tmc_be, _pair_mask, _rbf


@dataclass(frozen=True)
class CompleteChemistry:
    node: torch.Tensor
    pair: torch.Tensor
    ligand_node: torch.Tensor
    complete_be: torch.Tensor
    atom_mask: torch.Tensor
    candidate_mask: torch.Tensor
    atom_to_super: torch.Tensor
    metal_index: torch.Tensor


class AlphaTMC1(CoordinationJointEndpoint):
    architecture_version = "alphatmc1_complete_no_stage_c_film_v1"
    no_film_architecture_version = architecture_version
    film_architecture_version = "alphatmc1_complete_chemical_superedges_v1"
    model_name = "AlphaTMC 1"
    task = "complete_tmc_be"

    def __init__(self, config=None, vocabulary=None, *, task="complete_tmc_be"):
        if task != self.task:
            raise ValueError("AlphaTMC 1 accepts complete_tmc_be only")
        config = config or CoordinationJointConfig()
        if config.coordinate_output not in ("endpoint", "velocity"):
            raise ValueError("AlphaTMC1 coordinate_output must be endpoint or velocity")
        if config.stage_c_ligand_metal_film is None:
            config = replace(config, stage_c_ligand_metal_film=False)
        if config.shared_round_geometry is not None:
            if config.shared_round_geometry not in ("xt", "updated"):
                raise ValueError("Shared round geometry must be xt or updated")
            if (config.dynamic_layers, config.geometric_decoder_layers) != (3, 1):
                raise ValueError("Shared rounds require three interactions and one decoder layer")
            if (
                config.stage_c_ligand_metal_film
                or config.coordinate_output != "endpoint"
                or config.axiswise_coordinate_updates
            ):
                raise ValueError("Shared rounds use the equivariant no-FiLM endpoint decoder")
        super().__init__(config, vocabulary)
        # Shared coordinate blocks are retained; joint-only modules are absent.
        for name in (
            "state_forward",
            "state_reverse",
            "state_node",
            "readout",
            "state_pair_norm",
            "posterior_pair_projection",
            "coordination_table",
        ):
            delattr(self, name)
        p = self.config.pair_dim
        self.super_edge_projection = nn.Sequential(nn.Linear(8, p), nn.SiLU(), nn.Linear(p, p))
        self.super_pair_norm = nn.LayerNorm(p)
        self.fusion_gate = nn.Sequential(
            nn.Linear(3 * p, self.config.fusion_gate_hidden),
            nn.SiLU(),
            nn.Linear(self.config.fusion_gate_hidden, p),
        )
        nn.init.zeros_(self.fusion_gate[-1].weight)
        nn.init.zeros_(self.fusion_gate[-1].bias)
        if not self.config.gated_fusion:
            self.fusion_gate.requires_grad_(False)
        if self.config.stage_c_ligand_metal_film:
            self.architecture_version = self.film_architecture_version
        else:
            # Remove after initialization to keep all common weights and the
            # post-construction RNG identical to the FiLM control at a fixed seed.
            self.stage_c.conditioners = None

    def prepare_input(self, tmc_be, *, identifier="input"):
        from AlphaTMC.model.runtime.alphatmc_inputs import prepare_input

        return prepare_input(
            tmc_be,
            task=self.task,
            vocabulary=self.vocabulary,
            identifier=identifier,
            device=next(self.parameters()).device,
        )

    @staticmethod
    def explicit_superedges(ch, assignment, metal_mask):
        # Ordered supernode pairs: bond-order sum, outgoing/incoming donation
        # totals and their contact counts; final two channels identify metals.
        channels = torch.stack(
            (
                ch.covalent,
                ch.donation_out,
                ch.donation_in,
                (ch.covalent > 0).float(),
                (ch.donation_out > 0).float(),
                (ch.donation_in > 0).float(),
            ),
            -1,
        ).to(assignment.dtype)
        edges = torch.einsum("bns,bntf,btu->bsuf", assignment, channels, assignment)
        k = assignment.shape[-1]
        cross = ~torch.eye(k, device=edges.device, dtype=torch.bool)
        edges = edges * cross[None, ..., None]
        metal = torch.einsum("bns,bn->bs", assignment, metal_mask.to(assignment.dtype))
        return torch.cat(
            (
                edges,
                metal[:, :, None, None].expand(-1, -1, k, 1),
                metal[:, None, :, None].expand(-1, k, -1, 1),
            ),
            -1,
        )

    def _encode_complete_chemistry(
        self,
        *,
        elements,
        complete_be,
        atom_mask,
        candidate_mask,
        atom_to_super,
        atom_in_ring,
        metal_index,
        total_charge,
    ):
        """Static A/B directly encode complete chemistry; no coordinates or time."""
        cfg = self.config
        if complete_be.shape != (*elements.shape, elements.shape[1]):
            raise ValueError("Invalid BE input shape")
        _, n = elements.shape
        if not torch.isfinite(complete_be).all() or not torch.equal(complete_be, complete_be.round()):
            raise ValueError("Complete BE must contain finite integer entries")
        if bool((complete_be < 0).any()) or bool((complete_be > cfg.max_be_value).any()):
            raise ValueError("BE value exceeds configured embedding range; never silently clamp")
        if not torch.equal(
            candidate_mask,
            atom_mask & (torch.arange(n, device=elements.device)[None] != metal_index[:, None]),
        ):
            raise ValueError("Invalid candidate/metal masks")
        ch = decompose_tmc_be(complete_be.float(), atom_mask)
        metal_mask = atom_mask & ~candidate_mask
        valid = _pair_mask(atom_mask)
        h, pair = self.embed_atom_pairs(elements, ch, atom_mask, metal_mask, atom_in_ring, total_charge)
        h, pair = self.stage_a(h, pair, atom_mask)
        # Membership is derived without metal edges; features retain all coordination.
        ids = atom_to_super.clamp_min(0)
        n_super = int(ids.max()) + 1
        onehot = F.one_hot(ids, n_super).to(h.dtype) * atom_mask[..., None]
        counts = onehot.sum(1).clamp_min(1)
        super_mask = onehot.sum(1) > 0
        s = torch.einsum("bns,bnd->bsd", onehot, h) / counts[..., None]
        atom_summary = torch.stack(
            (
                torch.ones_like(ch.diagonal),
                ch.diagonal,
                elements.float() / 100,
                ch.covalent.sum(2) / 2,
                (ch.covalent > 0).sum(2) / 2,
                (ch.covalent > 1).sum(2) / 2,
                atom_in_ring.float(),
                metal_mask.float(),
            ),
            -1,
        ).to(h.dtype)
        pooled_summary = torch.einsum("bns,bnf->bsf", onehot, atom_summary)
        s = s + self.super_summary(pooled_summary)
        sp = torch.einsum("bns,bntp,btu->bsup", onehot, pair, onehot)
        sp = self.super_pair_projection(sp / (counts[:, :, None, None] * counts[:, None, :, None]))
        chemical_edges = self.explicit_superedges(ch, onehot, metal_mask)
        sp = (
            self.super_pair_norm(sp + self.super_edge_projection(chemical_edges))
            * _pair_mask(super_mask)[..., None]
        )
        s, sp = self.stage_b(s, sp, super_mask)
        ligand_node = s.gather(1, ids[..., None].expand(-1, -1, s.shape[-1])) * atom_mask[..., None]
        lifted = torch.einsum("bns,bsup,btu->bntp", onehot, sp, onehot)
        h = self.static_node_norm(h + self.broadcast_node(ligand_node)) * atom_mask[..., None]
        pair = self.static_pair_norm(pair + self.broadcast_pair(lifted)) * valid[..., None]
        return CompleteChemistry(
            h, pair, ligand_node, complete_be, atom_mask, candidate_mask, atom_to_super, metal_index
        )

    def encode_chemistry(self, *, ring_metadata=None, **inputs):
        c = self._encode_complete_chemistry(**inputs)
        groups = int(c.atom_to_super.clamp_min(0).max()) + 1
        assignment = F.one_hot(c.atom_to_super.clamp_min(0), groups).to(c.node.dtype) * c.atom_mask[..., None]
        if ring_metadata is None and self.ring_readout is not None:
            raise ValueError("Provide ring metadata derived from input chemistry")
        return JointConditioning(c, ring_metadata or {}, assignment, assignment.sum(1).clamp_min(1))

    def forward(
        self, inputs, states=None, coordinates=None, time=None, *, ring_metadata=None, return_aux=False
    ):
        cache = self.encode_chemistry(**inputs, ring_metadata=ring_metadata)
        return self.forward_with_conditioning(cache, states, coordinates, time, return_aux=return_aux)

    def forward_with_conditioning(
        self,
        conditioning,
        states=None,
        coordinates=None,
        time=None,
        *,
        return_endpoint=True,
        return_aux=False,
    ):
        # states is accepted solely for the common trainer calling convention;
        # neither q_t nor known coordination categories enter this architecture.
        if not return_endpoint:
            raise ValueError("AlphaTMC1 exposes coordinate predictions only")
        c = conditioning.chemistry
        if coordinates is None or time is None:
            raise ValueError("Provide current coordinates and time")
        if coordinates.shape != (*c.atom_mask.shape, 3) or time.numel() != len(coordinates):
            raise ValueError("Invalid coordinate/time shapes")
        valid = _pair_mask(c.atom_mask)
        phase = 2 * math.pi * time.float().reshape(-1, 1) * self.pair_time_frequencies.float()[None]
        temporal = self.pair_time_projection(torch.cat((phase.sin(), phase.cos()), -1).to(c.node.dtype))
        if self.config.shared_round_geometry is None:
            pair, distance, gate = self._fuse_geometry(c.pair, coordinates, temporal, valid)
            h, pair, endpoint = self._decode_once(c, pair, distance, coordinates)
        else:
            from torch.utils.checkpoint import checkpoint

            h, pair, endpoint = c.node, c.pair, coordinates
            for _ in range(3):
                reference = coordinates if self.config.shared_round_geometry == "xt" else endpoint
                args = (h, pair, endpoint, reference, temporal, valid, c.atom_mask)
                if self.training and torch.is_grad_enabled():
                    h, pair, endpoint, gate = checkpoint(self._shared_round, *args, use_reentrant=False)
                else:
                    h, pair, endpoint, gate = self._shared_round(*args)
        if self.ring_readout is not None:
            endpoint = self.ring_readout(
                endpoint, coordinates, c.node, h, pair, time, c.atom_mask, conditioning.ring_metadata
            )
        if self.config.coordinate_output == "velocity":
            # Interpret the decoder's net displacement as the velocity field.
            # There is no division by the remaining flow time.
            velocity = center_masked(endpoint - coordinates.float(), c.atom_mask)
            result = {"velocity": velocity}
        else:
            result = {"endpoint": endpoint}
        if return_aux:
            result.update(node=h, pair=pair, geometry_gate=gate)
        return result

    def _shared_round(self, h, pair, coordinates, reference, temporal, valid, mask):
        pair, distance, gate = self._fuse_geometry(pair, reference, temporal, valid)
        h, pair = self.stage_c(h, pair, mask, distance=distance)
        h, pair, coordinates = self.geometric_decoder(h, pair, coordinates, mask, return_features=True)
        return h, pair, coordinates, gate

    def _fuse_geometry(self, pair, coordinates, temporal, valid):
        with torch.autocast(device_type=coordinates.device.type, enabled=False):
            distance = (coordinates.float()[:, :, None] - coordinates.float()[:, None]).norm(dim=-1)
            radial = _rbf(distance, self.config.rbf_dim, self.config.cutoff)
        geometry = self.distance_input(radial.to(pair.dtype)) * valid[..., None]
        for block in self.distance_blocks:
            geometry = block(geometry, valid)
        geometry = self.distance_norm(geometry) * valid[..., None]
        gate = (
            self.fusion_gate(
                torch.cat((pair, geometry, temporal[:, None, None].expand_as(geometry)), -1)
            ).sigmoid()
            if self.config.gated_fusion
            else torch.ones_like(geometry)
        )
        pair = (self.dynamic_pair_norm(pair + gate * geometry) + temporal[:, None, None]) * valid[..., None]
        return pair, distance, gate

    def _decode_once(self, c, pair, distance, coordinates):
        condition = None
        if self.config.stage_c_ligand_metal_film:
            rows = torch.arange(len(coordinates), device=coordinates.device)
            metal = c.node[rows, c.metal_index][:, None].expand_as(c.node)
            metal_distance = distance[rows, :, c.metal_index, None].to(c.node.dtype)
            condition = (c.ligand_node, metal, metal_distance)
        h, pair = self.stage_c(c.node, pair, c.atom_mask, distance=distance, condition=condition)
        endpoint = self.geometric_decoder(h, pair, coordinates, c.atom_mask)
        return h, pair, endpoint
