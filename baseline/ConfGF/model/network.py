"""TMC-BE-conditioned ConfGF (ICML 2021), native PyTorch implementation.

Upstream: DeepGraphLearning/ConfGF @38aeb6c; MIT (docs/baselines.md).
GIN, distance score matching and coordinate Langevin equations follow upstream.
Adaptation: chemical embeddings accept directed BE, electron counts, charge and
all elements. No coordinate conditioning, radius edges, auxiliary loss or H repair.
"""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ConfGFConfig:
    hidden_dim: int = 256
    num_convs: int = 4
    order: int = 3
    sigma_begin: float = 10.0
    sigma_end: float = 0.01
    num_noise_level: int = 50
    anneal_power: float = 2.0
    steps_pos: int = 100
    step_lr_pos: float = 0.0000024
    clip: float = 1000.0
    distance_epsilon: float = 1e-12


class MLP(nn.Module):
    """Official MLP: Xavier weights, zero biases, internal ReLU only."""

    def __init__(self, dims):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i + 1 < len(self.layers):
                x = F.relu(x)
        return x


class GINE(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.mlp = MLP([hidden, hidden, hidden])
        self.register_buffer("eps", torch.tensor([0.0]))

    def forward(self, x, edge_index, edge_attr):
        source, dest = edge_index
        agg = torch.zeros_like(x).index_add_(0, dest, F.relu(x[source] + edge_attr))
        return self.mlp(agg + (1 + self.eps) * x)


def distances(pos, edge_index):
    return (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1, keepdim=True)


class ConfGFTMC(nn.Module):
    architecture_version = "confgf_tmc_fullH_v1"

    def __init__(self, config=None):
        super().__init__()
        self.config = config or ConfGFConfig()
        c = self.config
        if c.order != 3 or c.hidden_dim < 2 or c.num_convs < 1:
            raise ValueError("Use official order=3 and a nonempty GIN")
        h = c.hidden_dim
        self.node_emb = nn.Embedding(119, h)
        self.diagonal_emb = nn.Embedding(33, h)
        self.charge_emb = MLP([1, h, h])
        self.edge_embeddings = nn.ModuleList(nn.Embedding(n, h) for n in (33, 33, 2, 2, 4))
        self.input_mlp = MLP([1, h, h])
        self.convs = nn.ModuleList(GINE(h) for _ in range(c.num_convs))
        self.output_mlp = MLP([2 * h, h, h // 2, 1])
        self.register_buffer(
            "sigmas",
            torch.tensor(
                np.exp(np.linspace(np.log(c.sigma_begin), np.log(c.sigma_end), c.num_noise_level)),
                dtype=torch.float32,
            ),
        )

    def encode_chemistry(self, condition):
        c = condition
        node = self.node_emb(c.elements) + self.diagonal_emb(c.diagonal)
        node = node + self.charge_emb(c.charge[:, None])[c.batch]
        edge = sum(emb(c.pair_features[:, i]) for i, emb in enumerate(self.edge_embeddings))
        return node, edge

    def score_features(self, condition, d, encoded=None):
        node, edge = self.encode_chemistry(condition) if encoded is None else encoded
        edge = edge * self.input_mlp(d)
        x = node
        for i, conv in enumerate(self.convs):
            hidden = conv(x, condition.edge_index, edge)
            if i + 1 < len(self.convs):
                hidden = F.relu(hidden)
            x = x + hidden
        source, dest = condition.edge_index
        return torch.cat([x[source] * x[dest], edge], dim=-1)

    def readout(self, features):
        return self.output_mlp(features)

    def get_score(self, condition, d, sigma, encoded=None):
        return self.readout(self.score_features(condition, d, encoded)) * (1.0 / sigma)

    @staticmethod
    def symmetric_noise(condition, *, generator=None, raw_noise=None):
        """Same per-complex n^2 allocation and reciprocal index as official code."""
        c = condition
        if hasattr(c, "noise_indices"):
            if raw_noise is None:
                raw_noise = torch.randn(
                    c.noise_size, device=c.elements.device, dtype=c.charge.dtype, generator=generator
                )
            return raw_noise[c.noise_indices, None]
        graph = c.batch[c.edge_index[0]]
        offset = c.counts.cumsum(0) - c.counts
        start = (c.counts**2).cumsum(0) - c.counts**2
        local = c.edge_index.T - offset[graph, None]
        large, small = local.max(-1).values, local.min(-1).values
        idx = large * (large + 1) + small + start[graph]
        if raw_noise is None:
            raw_noise = torch.randn(
                int((c.counts**2).sum()), device=c.elements.device, dtype=c.charge.dtype, generator=generator
            )
        return raw_noise[idx, None]

    def forward(self, condition, positions, *, noise_level=None, raw_noise=None, generator=None):
        """Sum directed-edge losses per molecule, then average molecules (official)."""
        c = condition
        graph = c.batch[c.edge_index[0]]
        if noise_level is None:
            noise_level = torch.randint(
                len(self.sigmas), (len(c.counts),), device=self.sigmas.device, generator=generator
            )
        sigma = self.sigmas[noise_level][graph, None]
        with torch.no_grad():
            d = distances(positions, c.edge_index)
            noise = self.symmetric_noise(c, generator=generator, raw_noise=raw_noise)
            noisy = d + sigma * noise  # Official: do NOT clamp negative noisy distances.
            target = -1.0 / sigma.square() * (noisy - d)
        scores = self.get_score(c, noisy, sigma)
        per_edge = 0.5 * (scores - target).square().flatten() * sigma.flatten() ** self.config.anneal_power
        per_complex = per_edge.new_zeros(len(c.counts)).index_add_(0, graph, per_edge)
        return dict(
            loss=per_complex.mean(),
            per_complex=per_complex,
            per_edge=per_edge,
            scores=scores,
            target=target,
            noisy_distances=noisy,
            noise_level=noise_level,
        )

    def coordinate_score(self, condition, positions, score_d):
        source, dest = condition.edge_index
        d = distances(positions, condition.edge_index).clamp_min(self.config.distance_epsilon)
        edge_score = (1.0 / d) * (positions[source] - positions[dest]) * score_d
        return torch.zeros_like(positions).index_add_(0, source, edge_score)

    @torch.no_grad()
    def sample(self, condition, *, seed=2021, steps_per_level=None, initial_positions=None):
        """Official position Langevin sampler. Returns only final positions.

        Every noise level is visited, even in short smoke tests. Chemistry is
        cached within this call; coordinates are never initialized from GT.
        No recentering, optimization, bond repair or post-hoc hydrogen addition.
        """
        steps = self.config.steps_pos if steps_per_level is None else steps_per_level
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps_per_level must be a positive integer")
        was_training = self.training
        self.eval()
        try:
            gen = torch.Generator(device=self.sigmas.device).manual_seed(seed)
            shape = (len(condition.elements), 3)
            pos = (
                torch.randn(shape, device=self.sigmas.device, generator=gen)
                if initial_positions is None
                else initial_positions.clone()
            )
            if pos.shape != shape or not torch.isfinite(pos).all():
                raise ValueError("Invalid initial positions")
            encoded = self.encode_chemistry(condition)
            for sigma in self.sigmas:
                step = self.config.step_lr_pos * (sigma / self.sigmas[-1]) ** 2
                for _ in range(steps):
                    d = distances(pos, condition.edge_index)
                    noise = (
                        torch.randn(pos.shape, device=pos.device, dtype=pos.dtype, generator=gen)
                        * (2 * step).sqrt()
                    )
                    scores = self.get_score(condition, d, sigma, encoded=encoded)
                    grad = self.coordinate_score(condition, pos, scores)
                    norm = grad.norm(dim=-1, keepdim=True)
                    grad = grad * torch.where(
                        norm > self.config.clip, self.config.clip / norm, torch.ones_like(norm)
                    )
                    pos = pos + step * grad + noise
            if not torch.isfinite(pos).all():
                raise FloatingPointError("Nonfinite Langevin output")
            return pos
        finally:
            self.train(was_training)
