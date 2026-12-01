"""Invariant scalar messages and equivariant coordinate updates for endpoints."""

import copy
import torch
from torch import nn

from AlphaTMC.model.attention_numerics import normalized_qk_logits


class GeometricEndpointDecoder(nn.Module):
    def __init__(
        self, node_dim, pair_dim, layers=3, hidden_dim=128, rbf_dim=32, cutoff=12.0, update_last_scalar=True
    ):
        super().__init__()
        self.cutoff = cutoff
        self.register_buffer("centers", torch.linspace(0, cutoff, rbf_dim))
        self.messages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * node_dim + pair_dim + rbf_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                )
                for _ in range(layers)
            ]
        )
        self.coefficients = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(layers)])
        scalar_layers = layers if update_last_scalar else max(layers - 1, 0)
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(node_dim + hidden_dim, node_dim), nn.SiLU(), nn.Linear(node_dim, node_dim)
                )
                for _ in range(scalar_layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(node_dim) for _ in range(scalar_layers)])
        for head in self.coefficients:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, h, pair, coordinates, mask):
        from AlphaTMC.model.runtime.learned_prior_fm import center_masked

        y = center_masked(coordinates.float(), mask)
        n = y.shape[1]
        valid = mask[:, :, None] & mask[:, None, :] & ~torch.eye(n, device=y.device, dtype=torch.bool)[None]
        degree = valid.sum(-1).clamp_min(1)
        for index, (message, coefficient) in enumerate(zip(self.messages, self.coefficients)):
            direction = y[:, None, :, :] - y[:, :, None, :]
            distance = direction.norm(dim=-1)
            radial = torch.exp(
                -(((distance[..., None] - self.centers) / (self.cutoff / max(len(self.centers) - 1, 1))) ** 2)
            )
            inputs = torch.cat(
                (
                    h[:, :, None].expand(-1, -1, n, -1),
                    h[:, None].expand(-1, n, -1, -1),
                    pair,
                    radial.to(h.dtype),
                ),
                dim=-1,
            )
            m = message(inputs) * valid[..., None]
            a = coefficient(m).squeeze(-1).float() * valid
            delta = (a[..., None] * direction / (1 + distance[..., None])).sum(2) / degree[..., None]
            y = center_masked(y + delta, mask)
            if index < len(self.updates):
                pooled = m.sum(2) / degree[..., None]
                h = (
                    self.norms[index](h + self.updates[index](torch.cat((h, pooled), dim=-1)))
                    * mask[..., None]
                )
        return y


class RefreshedPairDecoderLayer(nn.Module):
    """Refresh pair context, attend over atoms, then make an equivariant step."""

    def __init__(
        self,
        node_dim,
        pair_dim,
        hidden_dim,
        rbf_dim,
        heads,
        *,
        joint_motion_branches=False,
        attention_qk_norm=False,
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
        # The primary name keeps mature checkpoint keys unchanged. Each
        # additional proposal owns the whole signed-coefficient MLP; attention,
        # pair refresh and scalar updates remain shared parameters.
        self.torsion_coefficients = copy.deepcopy(self.coefficients) if joint_motion_branches else None
        self.residual_coefficients = copy.deepcopy(self.coefficients) if joint_motion_branches else None

    def coefficient_network(self, motion_branch="pose"):
        if motion_branch == "pose":
            return self.coefficients
        if motion_branch == "torsion" and self.torsion_coefficients is not None:
            return self.torsion_coefficients
        if motion_branch == "residual" and self.residual_coefficients is not None:
            return self.residual_coefficients
        raise ValueError(f"Unavailable decoder motion branch: {motion_branch}")

    def forward(self, h, base_pair, radial, direction, distance, valid, mask, *, motion_branch="pose"):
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
            from AlphaTMC.model.pair_linear import factorized_node_pair_mlp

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
        # Updated atom features affect this layer's coordinates, including the
        # final layer. Thus there is no unused last-layer scalar update.
        if getattr(self, "factorized_pair_linear", False):
            signed = factorized_node_pair_mlp(self.coefficient_network(motion_branch), h, pair).float()
        else:
            hi = h[:, :, None].expand(-1, -1, n, -1)
            hj = h[:, None].expand(-1, n, -1, -1)
            signed = self.coefficient_network(motion_branch)(torch.cat((hi, hj, pair), -1)).float()
        coefficient = (weights * signed).mean(-1)
        delta = (coefficient[..., None] * direction / (1 + distance[..., None])).sum(2)
        return h, delta


class AttentionPairEndpointDecoder(nn.Module):
    """Three-step (configurable) pair-refresh attention endpoint decoder.

    C's pair is immutable conditioning. Each layer recomputes geometry from its
    current coordinates and refreshes pair features. No raw Cartesian projection,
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
        joint_motion_branches=False,
        attention_qk_norm=False,
    ):
        super().__init__()
        if layers < 1 or rbf_dim < 2 or cutoff <= 0:
            raise ValueError("Invalid endpoint decoder depth or radial basis")
        self.cutoff = cutoff
        self.joint_motion_branches = bool(joint_motion_branches)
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
                    joint_motion_branches=self.joint_motion_branches,
                    attention_qk_norm=self.attention_qk_norm,
                )
                for _ in range(layers)
            ]
        )

    def initialize_joint_motion_from_baseline(self):
        """Copy loaded primary readout weights into distinct proposal heads.

        Call after loading a mature one-proposal checkpoint. Do not call when
        resuming a trained three-proposal checkpoint: it would erase the two
        independently trained heads. No parameters are replaced or aliased.
        """
        if not self.joint_motion_branches:
            raise ValueError("Joint motion branches were not constructed")
        for layer in self.layers:
            state = layer.coefficients.state_dict()
            layer.torsion_coefficients.load_state_dict(state)
            layer.residual_coefficients.load_state_dict(state)

    def clone_proposal_heads_from_primary(self):
        """Public warm-start alias; see initialize_joint_motion_from_baseline."""
        self.initialize_joint_motion_from_baseline()

    def forward_branches(self, h, pair, coordinates, mask, *, geometry_context=None):
        """Independent pose/torsion/complement coordinate trajectories.

        Every branch begins at the same input coordinates, but recomputes its
        radial, pair and scalar context at its own evolving coordinates. There
        is no shared intermediate coordinate or full endpoint bypass. Ring
        shaping and final orthogonal composition are applied by the caller.
        """
        if not self.joint_motion_branches:
            raise ValueError("Joint motion branches were not constructed")
        return torch.stack(
            [
                self.forward(
                    h, pair, coordinates, mask, geometry_context=geometry_context, motion_branch=branch
                )
                for branch in ("pose", "torsion", "residual")
            ],
            dim=1,
        )

    def forward(self, h, pair, coordinates, mask, *, geometry_context=None, motion_branch="pose"):
        from AlphaTMC.model.runtime.learned_prior_fm import center_masked

        if coordinates.shape != (*mask.shape, 3) or h.shape[:2] != mask.shape:
            raise ValueError("Invalid decoder atom shapes")
        n = mask.shape[1]
        if pair.shape[:3] != (len(mask), n, n):
            raise ValueError("Invalid decoder pair shape")
        y = center_masked(coordinates.float(), mask)
        valid = mask[:, :, None] & mask[:, None, :] & ~torch.eye(n, device=y.device, dtype=torch.bool)[None]
        for layer in self.layers:
            if geometry_context is not None:
                # Refresh graph-defined sites/fragments from the evolving
                # decoder coordinates; keep the cached A/B tensors immutable.
                h, pair = geometry_context(h, pair, y)
            direction = y[:, None] - y[:, :, None]
            distance = direction.norm(dim=-1)
            radial = torch.exp(
                -(((distance[..., None] - self.centers) / (self.cutoff / (len(self.centers) - 1))) ** 2)
            )
            h, delta = layer(
                h, pair, radial.to(h.dtype), direction, distance, valid, mask, motion_branch=motion_branch
            )
            y = center_masked(y + delta, mask)
        return y
