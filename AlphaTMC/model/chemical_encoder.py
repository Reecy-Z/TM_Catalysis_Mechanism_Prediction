"""Static A/B encoder and checkpoint-compatible shared state embeddings.

Constructor order retains the historical initialization RNG, including the
Stage C placeholder that the joint model immediately replaces.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from AlphaTMC.model.runtime.coordination_discrete_flow import CoordinationVocabulary, instantiate
from .primitives import AtomEncoder, decompose_tmc_be, _pair_mask
from .blocks import AtomStack


@dataclass(frozen=True)
class CoordinationNetworkConfig:
    node_dim: int = 256
    pair_dim: int = 128
    msg_dim: int = 256
    triangle_dim: int = 24
    atom_attention_heads: int = 8
    atom_layers: int = 3
    ligand_layers: int = 3
    dynamic_layers: int = 6
    max_be_value: int = 32  # Masked diagonal maximum in the current LMDB is 18.
    attention_qk_norm: bool = True


@dataclass(frozen=True)
class CoordinationConditioning:
    node: torch.Tensor
    pair: torch.Tensor
    ligand_node: torch.Tensor
    masked_be: torch.Tensor
    atom_mask: torch.Tensor
    candidate_mask: torch.Tensor
    atom_to_super: torch.Tensor
    metal_index: torch.Tensor


class ChemicalInputEmbedder(nn.Module):
    """AlphaTMC chemical atom and ordered atom-pair input embeddings."""

    def __init__(self, d, p, max_be_value):
        super().__init__()
        self.atom_encoder = AtomEncoder(d, 64, max_be_value, time_embedding=False, ring_membership=True)
        self.charge_projection = nn.Linear(1, d, bias=False)
        self.chem_left, self.chem_right = nn.Linear(d, 32), nn.Linear(d, 32)
        self.edge_embeddings = nn.ModuleList(
            [nn.Embedding(max_be_value + 2, 16, padding_idx=0) for _ in range(3)]
        )
        self.chem_pair = nn.Sequential(nn.Linear(112, p), nn.SiLU(), nn.Linear(p, p))

    def embed_atom_pairs(self, elements, ch, atom_mask, metal_mask, atom_in_ring, total_charge):
        n = elements.shape[1]
        diagonal = ch.diagonal.long() + 1
        diagonal = diagonal.masked_fill(~atom_mask, 0)
        summary = torch.stack(
            (
                (ch.covalent > 0).sum(2),
                ch.covalent.sum(2),
                ch.donation_out.sum(2),
                ch.donation_in.sum(2),
                ch.diagonal,
                atom_in_ring,
            ),
            -1,
        ).float()
        h = (
            self.atom_encoder.element(elements)
            + torch.where(
                metal_mask[..., None],
                self.atom_encoder.metal_diagonal(diagonal),
                self.atom_encoder.ligand_diagonal(diagonal),
            )
            + self.atom_encoder.summary(summary)
        )
        h = (
            self.atom_encoder.norm(h + self.charge_projection(total_charge[:, None, None] / 16))
            * atom_mask[..., None]
        )
        valid = _pair_mask(atom_mask)
        edge = [
            emb((v.long() + 1).masked_fill(~valid, 0))
            for emb, v in zip(self.edge_embeddings, (ch.covalent, ch.donation_out, ch.donation_in))
        ]
        pair = (
            self.chem_pair(
                torch.cat(
                    (
                        self.chem_left(h)[:, :, None].expand(-1, -1, n, -1),
                        self.chem_right(h)[:, None].expand(-1, n, -1, -1),
                        *edge,
                    ),
                    -1,
                )
            )
            * valid[..., None]
        )
        return h, pair


class CoordinationDiscreteNetwork(ChemicalInputEmbedder):
    def __init__(self, config=None, vocabulary=None):
        config = config or CoordinationNetworkConfig()
        cfg = asdict(config)
        d, p = cfg["node_dim"], cfg["pair_dim"]
        if (
            d % cfg["atom_attention_heads"]
            or min(cfg["atom_layers"], cfg["ligand_layers"], cfg["dynamic_layers"]) < 1
        ):
            raise ValueError("Invalid attention width or block count")
        super().__init__(d, p, config.max_be_value)
        self.config = config
        self.vocabulary = vocabulary or CoordinationVocabulary()
        self.stage_a = AtomStack(cfg, cfg["atom_layers"])
        # Masked-input summaries, not donor counts or original L/X/Z metadata.
        self.super_summary = nn.Sequential(nn.Linear(8, d), nn.SiLU(), nn.Linear(d, d))
        self.super_pair_projection = nn.Linear(p, p)
        self.stage_b = AtomStack(cfg, cfg["ligand_layers"])
        self.broadcast_node = nn.Linear(d, d)
        self.broadcast_pair = nn.Linear(p, p)
        self.static_node_norm, self.static_pair_norm = nn.LayerNorm(d), nn.LayerNorm(p)
        self.state_forward = nn.Embedding(self.vocabulary.mask_id + 1, p)
        self.state_reverse = nn.Embedding(self.vocabulary.mask_id + 1, p)
        self.state_node = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer("pair_time_frequencies", torch.randn(128))
        self.pair_time_projection = nn.Linear(256, p)
        self.dynamic_pair_norm = nn.LayerNorm(p)
        self.stage_c = AtomStack(cfg, cfg["dynamic_layers"])
        self.readout = nn.Sequential(
            nn.LayerNorm(2 * p + 3 * d),
            nn.Linear(2 * p + 3 * d, d),
            nn.SiLU(),
            nn.Linear(d, self.vocabulary.mask_id),
        )

    def encode_chemistry(
        self,
        *,
        elements,
        masked_be,
        atom_mask,
        candidate_mask,
        atom_to_super,
        atom_in_ring,
        metal_index,
        total_charge,
    ):
        """Static cache builder: no time, current state, targets, or XYZ accepted."""
        cfg = self.config
        if masked_be.shape != (*elements.shape, elements.shape[1]):
            raise ValueError("Invalid BE input shape")
        b, n = elements.shape
        rows = torch.arange(b, device=elements.device)
        if bool((masked_be < 0).any()) or bool((masked_be > cfg.max_be_value).any()):
            raise ValueError("BE value exceeds configured embedding range; never silently clamp")
        if bool((masked_be[rows, metal_index] * candidate_mask).any()) or bool(
            (masked_be[rows, :, metal_index] * candidate_mask).any()
        ):
            raise ValueError("Static input is not fully coordination-masked")
        if not torch.equal(
            candidate_mask,
            atom_mask & (torch.arange(n, device=elements.device)[None] != metal_index[:, None]),
        ):
            raise ValueError("Invalid candidate/metal masks")
        ch = decompose_tmc_be(masked_be.float(), atom_mask)
        metal_mask = atom_mask & ~candidate_mask
        valid = _pair_mask(atom_mask)
        h, pair = self.embed_atom_pairs(elements, ch, atom_mask, metal_mask, atom_in_ring, total_charge)
        h, pair = self.stage_a(h, pair, atom_mask)
        # Pool ligand components without any knowledge of their future donors.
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
        s, sp = self.stage_b(s, sp, super_mask)
        ligand_node = s.gather(1, ids[..., None].expand(-1, -1, s.shape[-1])) * atom_mask[..., None]
        lifted = torch.einsum("bns,bsup,btu->bntp", onehot, sp, onehot)
        h = self.static_node_norm(h + self.broadcast_node(ligand_node)) * atom_mask[..., None]
        pair = self.static_pair_norm(pair + self.broadcast_pair(lifted)) * valid[..., None]
        return CoordinationConditioning(
            h, pair, ligand_node, masked_be, atom_mask, candidate_mask, atom_to_super, metal_index
        )
