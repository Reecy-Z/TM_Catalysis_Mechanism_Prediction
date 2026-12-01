"""Full-atom attention endpoint decoder, single coordinate proposal."""

import torch
from torch import nn
from .attention_numerics import normalized_qk_logits
from .pair_linear import factorized_node_pair_mlp


class RefreshedPairDecoderLayer(nn.Module):
    """Refresh pair context, attend over atoms, then make an equivariant step."""

    def __init__(
        self, node_dim, pair_dim, hidden_dim, rbf_dim, heads, *, attention_qk_norm=False, axiswise=False
    ):
        super().__init__()
        if heads < 1 or hidden_dim % heads:
            raise ValueError("Decoder heads must divide hidden_dim")
        self.heads, self.width = heads, hidden_dim // heads
        self.attention_qk_norm = bool(attention_qk_norm)
        self.node_norm = nn.LayerNorm(node_dim)
        self.base_pair_norm = nn.LayerNorm(pair_dim)
        self.base_pair_projection = nn.Linear(pair_dim, pair_dim)
        self.radial_projection = nn.Linear(rbf_dim, pair_dim)
        self.node_left = nn.Linear(node_dim, pair_dim)
        self.node_right = nn.Linear(node_dim, pair_dim, bias=False)
        self.node_pair_projection = nn.Linear(pair_dim, pair_dim)
        self.fusion_norm = nn.LayerNorm(pair_dim)
        self.transition_norm = nn.LayerNorm(pair_dim)
        self.transition_left = nn.Linear(pair_dim, 2 * pair_dim)
        self.transition_right = nn.Linear(pair_dim, 2 * pair_dim)
        self.transition_out = nn.Linear(2 * pair_dim, pair_dim)
        self.query = nn.Linear(node_dim, hidden_dim, bias=False)
        self.key = nn.Linear(node_dim, hidden_dim, bias=False)
        self.pair_bias = nn.Linear(pair_dim, heads, bias=False)
        self.radial_bias = nn.Linear(rbf_dim, heads, bias=False)
        self.value = nn.Sequential(
            nn.Linear(2 * node_dim + pair_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.node_update = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, node_dim), nn.SiLU(), nn.Linear(node_dim, node_dim)
        )
        self.output_node_norm = nn.LayerNorm(node_dim)
        self.coefficients = nn.Sequential(
            nn.Linear(2 * node_dim + pair_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, heads)
        )
        nn.init.normal_(self.coefficients[-1].weight, std=0.01)
        nn.init.zeros_(self.coefficients[-1].bias)
        self.axiswise = axiswise
        if axiswise:
            # Keep the initialization of every shared layer paired with the scalar control.
            with torch.random.fork_rng(devices=[]):
                output = nn.Linear(hidden_dim, 3 * heads)
                nn.init.normal_(output.weight, std=0.01)
                nn.init.zeros_(output.bias)
            self.coefficients[-1] = output

    def refresh_and_attend(self, h, base_pair, radial, valid, mask):
        from torch.nn import functional as F

        b, n, _ = h.shape
        normalized = self.node_norm(h)
        node_pair = self.node_pair_projection(
            F.silu(self.node_left(normalized)[:, :, None] + self.node_right(normalized)[:, None])
        )
        pair = (
            self.fusion_norm(
                self.base_pair_projection(self.base_pair_norm(base_pair))
                + self.radial_projection(radial)
                + node_pair
            )
            * valid[..., None]
        )
        transition = self.transition_norm(pair)
        pair = (
            pair
            + self.transition_out(
                F.silu(self.transition_left(transition)) * self.transition_right(transition)
            )
        ) * valid[..., None]
        q = self.query(normalized).reshape(b, n, self.heads, self.width)
        k = self.key(normalized).reshape(b, n, self.heads, self.width)
        if self.attention_qk_norm:
            logits = normalized_qk_logits(q, k)
            # Projections retain AMP; combine their scores without BF16
            # rounding and retain the resulting precision through softmax.
            logits = (
                logits + self.pair_bias(pair).to(logits.dtype) + self.radial_bias(radial).to(logits.dtype)
            )
        else:
            logits = torch.einsum("bihc,bjhc->bijh", q, k) / self.width**0.5
            logits = logits + self.pair_bias(pair) + self.radial_bias(radial)
        # Float32, exactly zero for padding and for rows without valid keys.
        attention_logits = logits if self.attention_qk_norm else logits.float()
        weights = torch.softmax(attention_logits.masked_fill(~valid[..., None], -1e9), dim=2)
        weights = weights * valid[..., None]
        weights = weights / weights.sum(2, keepdim=True).clamp_min(1e-12)
        if getattr(self, "factorized_pair_linear", False):
            values = factorized_node_pair_mlp(self.value, h, pair).reshape(b, n, n, self.heads, self.width)
        else:
            hi = h[:, :, None].expand(-1, -1, n, -1)
            hj = h[:, None].expand(-1, n, -1, -1)
            values = self.value(torch.cat((hi, hj, pair), -1)).reshape(b, n, n, self.heads, self.width)
        if self.attention_qk_norm:
            with torch.autocast(device_type=values.device.type, enabled=False):
                pooled = (weights[..., None] * values.to(weights.dtype)).sum(2).flatten(-2)
        else:
            pooled = (weights[..., None].to(values.dtype) * values).sum(2).flatten(-2)
        h = self.output_node_norm(h + self.node_update(torch.cat((h, pooled), -1))) * mask[..., None]
        return h, pair, weights

    def signed_coefficients(self, h, pair):
        if getattr(self, "factorized_pair_linear", False):
            return factorized_node_pair_mlp(self.coefficients, h, pair).float()
        n = h.shape[1]
        hi = h[:, :, None].expand(-1, -1, n, -1)
        hj = h[:, None].expand(-1, n, -1, -1)
        return self.coefficients(torch.cat((hi, hj, pair), -1)).float()

    def forward(self, h, base_pair, radial, direction, distance, valid, mask):
        h, pair, weights = self.refresh_and_attend(h, base_pair, radial, valid, mask)
        signed = self.signed_coefficients(h, pair)
        if self.axiswise:
            xyz = signed.reshape(*weights.shape, 3)
            coefficient = (weights[..., None] * xyz).mean(-2)
        else:
            coefficient = (weights * signed).mean(-1, keepdim=True)
        delta = (coefficient * direction / (1 + distance[..., None])).sum(2)
        return h, delta, pair


class AttentionPairEndpointDecoder(nn.Module):
    """Three-step (configurable) pair-refresh attention endpoint decoder.

    Each layer refreshes its pair from the current coordinates and atom features.
    The base pair is either the Stage C output or the preceding layer's refreshed pair. No raw Cartesian projection,
    learned vector state, extra triangle stack, or local/global split is used.
    """

    def __init__(
        self,
        node_dim,
        pair_dim,
        layers=3,
        hidden_dim=128,
        rbf_dim=32,
        cutoff=12.0,
        heads=8,
        *,
        attention_qk_norm=False,
        axiswise=False,
        carry_pair=False,
    ):
        super().__init__()
        if layers < 1 or rbf_dim < 2 or cutoff <= 0:
            raise ValueError("Invalid endpoint decoder depth or radial basis")
        self.cutoff = cutoff
        self.carry_pair = carry_pair
        self.attention_qk_norm = bool(attention_qk_norm)
        self.register_buffer("centers", torch.linspace(0, cutoff, rbf_dim))
        self.layers = nn.ModuleList(
            [
                RefreshedPairDecoderLayer(
                    node_dim,
                    pair_dim,
                    hidden_dim,
                    rbf_dim,
                    heads,
                    attention_qk_norm=self.attention_qk_norm,
                    axiswise=axiswise,
                )
                for _ in range(layers)
            ]
        )

    def forward(self, h, pair, coordinates, mask, *, return_features=False):
        from AlphaTMC.model.runtime.learned_prior_fm import center_masked

        if coordinates.shape != (*mask.shape, 3) or h.shape[:2] != mask.shape:
            raise ValueError("Invalid decoder atom shapes")
        n = mask.shape[1]
        if pair.shape[:3] != (len(mask), n, n):
            raise ValueError("Invalid decoder pair shape")
        y = center_masked(coordinates.float(), mask)
        valid = mask[:, :, None] & mask[:, None, :] & ~torch.eye(n, device=y.device, dtype=torch.bool)[None]
        for layer in self.layers:
            direction = y[:, None] - y[:, :, None]
            distance = direction.norm(dim=-1)
            radial = torch.exp(
                -(((distance[..., None] - self.centers) / (self.cutoff / (len(self.centers) - 1))) ** 2)
            )
            h, delta, refreshed_pair = layer(h, pair, radial.to(h.dtype), direction, distance, valid, mask)
            if self.carry_pair:
                pair = refreshed_pair
            y = center_masked(y + delta, mask)
        if return_features:
            return h, refreshed_pair, y
        return y
