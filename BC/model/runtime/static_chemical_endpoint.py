"""Graph-only A/B conditioning and coordinate/time-dependent C endpoint model.

Explicit conditioning is reusable within one inference trajectory. It must be
rebuilt after a graph, atom order, mask, device, dtype, or weight change. During
training use forward(), which recomputes conditioning without detaching it.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from .tmc_be_hierarchical_flow import (
    NodePairUpdate,
    _pair_mask,
)
from .scalar_pair_endpoint import ScalarAttentionV2
from AlphaTMC.model.attention_numerics import normalized_qk_logits


class DirectedTriangle(nn.Module):
    """Gated AF3-style outgoing/incoming contractions (not path multiplication)."""

    def __init__(self, pair_dim, hidden_dim, outgoing):
        super().__init__()
        self.outgoing = outgoing
        self.norm = nn.LayerNorm(pair_dim)
        self.left = nn.Linear(pair_dim, hidden_dim)
        self.right = nn.Linear(pair_dim, hidden_dim)
        self.left_gate = nn.Linear(pair_dim, hidden_dim)
        self.right_gate = nn.Linear(pair_dim, hidden_dim)
        self.center_norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, pair_dim)
        self.output_gate = nn.Linear(pair_dim, pair_dim)
        for gate in (self.left_gate, self.right_gate, self.output_gate):
            nn.init.zeros_(gate.weight)
            nn.init.ones_(gate.bias)

    def forward(self, pair, valid):
        z = self.norm(pair)
        a = self.left(z) * self.left_gate(z).sigmoid() * valid[..., None]
        b = self.right(z) * self.right_gate(z).sigmoid() * valid[..., None]
        equation = "bikc,bjkc->bijc" if self.outgoing else "bkic,bkjc->bijc"
        update = torch.einsum(equation, a, b)
        # Mask bias as well: a pair with no valid third node has zero update.
        m = valid.to(z.dtype)
        support = (m @ m.transpose(-1, -2) if self.outgoing else m.transpose(-1, -2) @ m) > 0
        return (
            self.out(self.center_norm(update)) * self.output_gate(z).sigmoid() * (valid & support)[..., None]
        )


class PairTransition(nn.Module):
    def __init__(self, pair_dim, expansion=2):
        super().__init__()
        self.norm = nn.LayerNorm(pair_dim)
        self.left = nn.Linear(pair_dim, expansion * pair_dim)
        self.right = nn.Linear(pair_dim, expansion * pair_dim)
        self.out = nn.Linear(expansion * pair_dim, pair_dim)

    def forward(self, pair, valid):
        z = self.norm(pair)
        return self.out(F.silu(self.left(z)) * self.right(z)) * valid[..., None]


class PairBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        p, c = cfg["pair_dim"], cfg["triangle_dim"]
        self.outgoing = DirectedTriangle(p, c, True)
        self.incoming = DirectedTriangle(p, c, False)
        self.transition = PairTransition(p)

    def forward(self, pair, valid):
        pair = pair + self.outgoing(pair, valid)
        pair = pair + self.incoming(pair, valid)
        return (pair + self.transition(pair, valid)) * valid[..., None]


class ChemicalAttention(ScalarAttentionV2):
    """Pair-biased scalar attention with no coordinate input or distance bias."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_parameter("distance_decay", None)

    def forward(self, h, pair, valid, mask):
        b, n, _ = h.shape
        q = self.query(h).reshape(b, n, self.heads, self.width)
        k = self.key(h).reshape(b, n, self.heads, self.width)
        if self.attention_qk_norm:
            logits = normalized_qk_logits(q, k)
            pair_bias = self.pair_bias(pair)
            with torch.autocast(device_type=h.device.type, enabled=False):
                logits = logits + pair_bias.to(logits.dtype)
                weights = torch.softmax(logits.masked_fill(~valid[..., None], -1e9), 2) * valid[..., None]
        else:
            logits = torch.einsum("bihc,bjhc->bijh", q, k) / math.sqrt(self.width)
            logits = logits + self.pair_bias(pair)
            weights = torch.softmax(logits.float().masked_fill(~valid[..., None], -1e9), 2).to(h.dtype)
        if getattr(self, "factorized_pair_linear", False):
            from AlphaTMC.model.pair_linear import factorized_node_pair_mlp

            value = factorized_node_pair_mlp(self.value, h, pair) * valid[..., None]
        else:
            inputs = torch.cat(
                (h[:, :, None].expand(-1, -1, n, -1), h[:, None].expand(-1, n, -1, -1), pair), -1
            )
            value = self.value(inputs) * valid[..., None]
        if self.attention_qk_norm:
            with torch.autocast(device_type=h.device.type, enabled=False):
                message = (
                    (weights[..., None] * value.to(weights.dtype).reshape(b, n, n, self.heads, self.width))
                    .sum(2)
                    .flatten(-2)
                    .to(h.dtype)
                )
        else:
            message = (weights[..., None] * value.reshape(b, n, n, self.heads, self.width)).sum(2).flatten(-2)
        return self.norm(h + self.node_update(torch.cat((h, message), -1))) * mask[..., None]


class AtomStack(nn.Module):
    def __init__(self, cfg, depth, dynamic=False):
        super().__init__()
        d, p = cfg["node_dim"], cfg["pair_dim"]
        self.dynamic = dynamic
        self.blocks = nn.ModuleList([PairBlock(cfg) for _ in range(depth)])
        self.node_pair = nn.ModuleList([NodePairUpdate(d, p) for _ in range(depth)])
        attention = ScalarAttentionV2 if dynamic else ChemicalAttention
        attention_options = {"attention_qk_norm": cfg.get("attention_qk_norm", False)}
        if dynamic:
            attention_options["attention_qk_fp32"] = cfg.get("attention_qk_fp32", False)
        self.attention = nn.ModuleList(
            [
                attention(d, p, cfg["msg_dim"], cfg["atom_attention_heads"], **attention_options)
                for _ in range(depth)
            ]
        )
        self.conditioners = (
            nn.ModuleList(
                [nn.Sequential(nn.Linear(2 * d + 1, d), nn.SiLU(), nn.Linear(d, 2 * d)) for _ in range(depth)]
            )
            if dynamic
            else None
        )

    def forward(self, h, pair, mask, *, distance=None, condition=None):
        valid = _pair_mask(mask)
        for i, (block, node_pair, attention) in enumerate(zip(self.blocks, self.node_pair, self.attention)):
            if self.dynamic:
                gamma, beta = self.conditioners[i](torch.cat(condition, -1)).chunk(2, -1)
                h = ((1 + gamma.tanh()) * h + beta) * mask[..., None]
            pair = block(pair + node_pair(h, valid), valid)
            h = attention(h, pair, distance, valid, mask) if self.dynamic else attention(h, pair, valid, mask)
        return h, pair


@dataclass(frozen=True)
class ChemicalConditioning:
    node: torch.Tensor
    pair: torch.Tensor
    ligand: torch.Tensor
    metal: torch.Tensor
    mask: torch.Tensor
    atom_to_super: torch.Tensor
    super_mask: torch.Tensor
    is_metal_super: torch.Tensor
    metal_index: torch.Tensor
    electronic: torch.Tensor
    edges: torch.Tensor
    super_pair: torch.Tensor
    ring_shape_metadata: dict[str, torch.Tensor] | None = None
    joint_topology: dict[str, torch.Tensor] | None = None
