"""Scalar-only A/B/C trunk with atom-derived chemical pairs and endpoint readout.

Coordinates enter through invariant distances until the geometric decoder.
There are no learned vector features, rigid heads, or core velocity assembly.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

from AlphaTMC.model.attention_numerics import normalized_qk_logits


class ScalarAttentionV2(nn.Module):
    """The attention V2 scalar branch, without vector parameters or computation."""

    def __init__(
        self, node_dim, pair_dim, msg_dim, heads, *, attention_qk_fp32=False, attention_qk_norm=False
    ):
        super().__init__()
        if heads < 1 or msg_dim % heads:
            raise ValueError("heads must divide msg_dim")
        self.heads, self.width = heads, msg_dim // heads
        # A runtime precision policy, with no new parameters/state-dict keys.
        # Default off preserves the computation of existing checkpoints.
        self.attention_qk_fp32 = bool(attention_qk_fp32)
        self.attention_qk_norm = bool(attention_qk_norm)
        if self.attention_qk_fp32 and self.attention_qk_norm:
            raise ValueError("Normalized BF16 Q/K and unnormalized FP32 Q/K policies are mutually exclusive")
        self.query = nn.Linear(node_dim, msg_dim, bias=False)
        self.key = nn.Linear(node_dim, msg_dim, bias=False)
        self.pair_bias = nn.Linear(pair_dim, heads, bias=False)
        self.distance_decay = nn.Parameter(torch.full((heads,), -1.0))
        self.value = nn.Sequential(
            nn.Linear(2 * node_dim + pair_dim, msg_dim), nn.SiLU(), nn.Linear(msg_dim, msg_dim), nn.SiLU()
        )
        self.node_update = nn.Sequential(
            nn.Linear(node_dim + msg_dim, node_dim), nn.SiLU(), nn.Linear(node_dim, node_dim)
        )
        self.norm = nn.LayerNorm(node_dim)

    def forward(self, h, pair, distance, valid, mask):
        b, n, _ = h.shape
        q = self.query(h).reshape(b, n, self.heads, self.width)
        k = self.key(h).reshape(b, n, self.heads, self.width)
        if self.attention_qk_norm:
            logits = normalized_qk_logits(q, k)
            pair_bias = self.pair_bias(pair)
            with torch.autocast(device_type=h.device.type, enabled=False):
                dtype = logits.dtype
                logits = (
                    logits
                    + pair_bias.to(dtype)
                    - F.softplus(self.distance_decay.to(dtype)) * distance.to(dtype)[..., None]
                )
                attention = (
                    torch.softmax(logits.masked_fill(~valid[..., None], -1e9), dim=2) * valid[..., None]
                )
        elif self.attention_qk_fp32:
            pair_bias = self.pair_bias(pair)
            # Keep the learned projections/value path under AMP, but do not
            # quantize large QK scores before pair/distance biases and softmax.
            # Casting a BF16 dot product afterwards cannot recover lost gaps.
            with torch.autocast(device_type=h.device.type, enabled=False):
                logits = torch.einsum("bihc,bjhc->bijh", q.float(), k.float()) / math.sqrt(self.width)
                logits = (
                    logits
                    + pair_bias.float()
                    - F.softplus(self.distance_decay.float()) * distance.float()[..., None]
                )
                attention = torch.softmax(logits.masked_fill(~valid[..., None], -1e9), dim=2).to(h.dtype)
        else:
            logits = torch.einsum("bihc,bjhc->bijh", q, k) / math.sqrt(self.width)
            logits = logits + self.pair_bias(pair) - F.softplus(self.distance_decay) * distance[..., None]
            attention = torch.softmax(logits.float().masked_fill(~valid[..., None], -1e9), dim=2).to(h.dtype)
        if getattr(self, "factorized_pair_linear", False):
            from AlphaTMC.model.pair_linear import factorized_node_pair_mlp

            value = factorized_node_pair_mlp(self.value, h, pair) * valid[..., None]
        else:
            inputs = torch.cat(
                (h[:, :, None].expand(-1, -1, n, -1), h[:, None].expand(-1, n, -1, -1), pair), dim=-1
            )
            value = self.value(inputs) * valid[..., None]
        if self.attention_qk_norm:
            with torch.autocast(device_type=h.device.type, enabled=False):
                aggregate = (
                    (
                        attention[..., None]
                        * value.to(attention.dtype).reshape(b, n, n, self.heads, self.width)
                    )
                    .sum(2)
                    .flatten(-2)
                    .to(h.dtype)
                )
        else:
            aggregate = (
                (attention[..., None] * value.reshape(b, n, n, self.heads, self.width)).sum(2).flatten(-2)
            )
        return self.norm(h + self.node_update(torch.cat((h, aggregate), dim=-1))) * mask[..., None]
