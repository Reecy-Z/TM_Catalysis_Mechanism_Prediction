"""TMC-BE conditioned GeoDiff, native-PyTorch port of the MIT-licensed authors' code.

Upstream: MinkaiXu/GeoDiff @ ea0ca480 (docs/baselines.md). Preserves SchNet/global +
GINE/local, distance-score heads, eq_transform and the 2:5 diffusion objective.
The input adaptation encodes Z, BE diagonal, Q, ordered BE entries and counting
masks. No hierarchy, pretrained encoder, geometry template or H placement head.
"""

from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GeoDiffConfig:
    hidden_dim: int = 128
    num_convs: int = 6
    num_convs_local: int = 4
    cutoff: float = 10.0
    edge_order: int = 3
    num_diffusion_timesteps: int = 5000
    beta_start: float = 1e-7
    beta_end: float = 2e-3
    global_loss_weight: float = 2.0
    local_loss_weight: float = 5.0
    distance_epsilon: float = 1e-8
    residual_init_scale: float = 0.01
    score_init_scale: float = 0.01


def mlp(inp, hidden, out):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, out))


def scatter_sum(src, index, n):
    return src.new_zeros((n,) + src.shape[1:]).index_add(0, index, src)


def center(pos, condition):
    means = scatter_sum(pos, condition.batch, len(condition.counts)) / condition.counts[:, None]
    return pos - means[condition.batch]


def eq_transform(score, pos, edges, distance, epsilon=1e-8):
    i, j = edges
    force = (pos[i] - pos[j]) / distance.clamp_min(epsilon)[:, None] * score[:, None]
    return scatter_sum(force, i, len(pos)) - scatter_sum(force, j, len(pos))


class ShiftedSoftplus(nn.Module):
    def forward(self, x):
        return F.softplus(x) - math.log(2)


class ChemicalNodes(nn.Module):
    def __init__(self, h, global_branch=False):
        super().__init__()
        self.element = nn.Embedding(119, h, max_norm=10.0 if global_branch else None)
        self.electrons = nn.Embedding(33, h)
        self.charge = mlp(1, h, h)

    def forward(self, c):
        q = c.charge.to(self.element.weight.dtype)
        return self.element(c.elements) + self.electrons(c.diagonal) + self.charge(q[:, None] / 8)[c.batch]


class ChemicalEdges(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.forward_be = nn.Embedding(33, h)
        self.reverse_be = nn.Embedding(33, h)
        self.forward_mask = nn.Embedding(2, h)
        self.reverse_mask = nn.Embedding(2, h)
        self.hop = nn.Embedding(4, h)
        self.distance = mlp(1, h, h)

    def forward(self, d, pair):
        chemistry = (
            self.forward_be(pair[:, 0])
            + self.reverse_be(pair[:, 1])
            + self.forward_mask(pair[:, 2])
            + self.reverse_mask(pair[:, 3])
            + self.hop(pair[:, 4])
        )
        return self.distance(d[:, None]) * chemistry


class SchNetInteraction(nn.Module):
    def __init__(self, h, cutoff):
        super().__init__()
        self.cutoff = cutoff
        self.filter = nn.Sequential(nn.Linear(h, h), ShiftedSoftplus(), nn.Linear(h, h))
        self.lin1 = nn.Linear(h, h, bias=False)
        self.lin2 = nn.Linear(h, h)
        self.act = ShiftedSoftplus()
        self.lin = nn.Linear(h, h)
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.zeros_(self.lin2.bias)

    def forward(self, x, edges, d, attr):
        i, j = edges  # PyG source-to-target convention
        cutoff = 0.5 * (torch.cos(d * math.pi / self.cutoff) + 1) * (d <= self.cutoff)
        weights = self.filter(attr) * cutoff[:, None]
        messages = self.lin1(x)[i] * weights
        agg = scatter_sum(messages, j, len(x))
        return x + self.lin(self.act(self.lin2(agg)))


class GeoDiffTMC(nn.Module):
    architecture_version = "geodiff_tmc_fullH_v1"

    def __init__(self, config=None):
        super().__init__()
        self.config = config or GeoDiffConfig()
        c = self.config
        if c.num_diffusion_timesteps < 2 or not 0 < c.beta_start <= c.beta_end < 1:
            raise ValueError("Invalid diffusion schedule")
        if not 1 <= c.edge_order <= 3 or min(c.num_convs, c.num_convs_local) < 1:
            raise ValueError("Invalid graph/layer configuration")
        h = c.hidden_dim
        self.global_nodes = ChemicalNodes(h, True)
        self.local_nodes = ChemicalNodes(h)
        # Author forward uses edge_encoder_global in BOTH branches. Share it,
        # omitting the author's unused second encoder parameters.
        self.edges = ChemicalEdges(h)
        self.global_layers = nn.ModuleList([SchNetInteraction(h, c.cutoff) for _ in range(c.num_convs)])
        self.local_layers = nn.ModuleList([mlp(h, h, h) for _ in range(c.num_convs_local)])
        self.global_head = mlp(2 * h, h, h // 2)
        self.global_out = nn.Linear(h // 2, 1)
        self.local_head = mlp(2 * h, h, h // 2)
        self.local_out = nn.Linear(h // 2, 1)
        # Explicit-H complexes have much larger summed neighborhoods than the
        # original organic benchmark. Small residual/head initialization avoids
        # exploding random scores, without changing forward equations or loss.
        # Set both scales to 1 for unscaled upstream-style initialization.
        if not 0 < c.residual_init_scale <= 1 or not 0 < c.score_init_scale <= 1:
            raise ValueError("Initialization scales must be in (0,1]")
        with torch.no_grad():
            for layer in [l.lin for l in self.global_layers] + [l[-1] for l in self.local_layers]:
                layer.weight.mul_(c.residual_init_scale)
                layer.bias.mul_(c.residual_init_scale)
            for layer in [self.global_out, self.local_out]:
                layer.weight.mul_(c.score_init_scale)
                layer.bias.mul_(c.score_init_scale)
        beta = (
            torch.sigmoid(torch.linspace(-6, 6, c.num_diffusion_timesteps)) * (c.beta_end - c.beta_start)
            + c.beta_start
        )
        self.register_buffer("betas", beta)
        self.register_buffer("alphas", (1 - beta).cumprod(0))

    def forward(self, condition, pos):
        c = condition
        if pos.shape != (len(c.elements), 3):
            raise ValueError("All explicit atoms must have coordinates")
        i, j = c.edge_index
        d = (pos[i] - pos[j]).norm(dim=-1)
        local_all = (c.pair_features[:, 4] > 0) & (c.pair_features[:, 4] <= self.config.edge_order)
        selected = local_all | (d <= self.config.cutoff)
        edges, d, local = c.edge_index[:, selected], d[selected], local_all[selected]
        attr = self.edges(d, c.pair_features[selected])
        hg, hl = self.global_nodes(c), self.local_nodes(c)
        for layer in self.global_layers:
            hg = layer(hg, edges, d, attr)
        le = edges[:, local]
        li, lj = le
        local_attr = attr[local]
        for k, layer in enumerate(self.local_layers):
            message = F.relu(hl[li] + local_attr)
            updated = layer(hl + scatter_sum(message, lj, len(hl)))
            if k + 1 < len(self.local_layers):
                updated = F.relu(updated)
            hl = hl + updated
        i, j = edges
        # MLP widths / activations: 2H -> H -> H/2 -> 1, as upstream.
        sg = self.global_out(F.relu(self.global_head(torch.cat([hg[i] * hg[j], attr], -1)))).squeeze(-1)
        sl = self.local_out(F.relu(self.local_head(torch.cat([hl[li] * hl[lj], local_attr], -1)))).squeeze(-1)
        return dict(global_score=sg, local_score=sl, edges=edges, distance=d, local=local)

    def loss(self, condition, target, *, timesteps=None, noise=None, generator=None):
        """Author reweighted coordinate perturbation and distance-denoising loss.

        x_t = x_0 + sigma_t eps; d_target = (d_0-d_t)/sigma_t.
        Atom-mean [2*||global error||² + 5*||local error||²]. Includes ALL H.
        """
        c = condition
        if target.shape != (len(c.elements), 3) or not torch.isfinite(target).all():
            raise ValueError("Invalid all-atom target")
        g = len(c.counts)
        if timesteps is None:
            t = torch.randint(len(self.alphas), (g // 2 + 1,), device=target.device, generator=generator)
            timesteps = torch.cat([t, len(self.alphas) - t - 1])[:g]
        if noise is None:
            noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
        sigma = ((1 - self.alphas[timesteps]) / self.alphas[timesteps]).sqrt()
        noisy = target + sigma[c.batch, None] * noise
        out = self(c, noisy)
        edges, d, local = out["edges"], out["distance"], out["local"]
        i, j = edges
        d0 = (target[i] - target[j]).norm(dim=-1)
        dt = (d0 - d) / sigma[c.batch[i]]
        transform = lambda score, e, ds: eq_transform(score, noisy, e, ds, self.config.distance_epsilon)
        glob = ~local
        error_g = transform(out["global_score"][glob] - dt[glob], edges[:, glob], d[glob])
        error_l = transform(out["local_score"] - dt[local], edges[:, local], d[local])
        lg = self.config.global_loss_weight * error_g.square().sum(-1)
        ll = self.config.local_loss_weight * error_l.square().sum(-1)
        each = lg + ll
        hm = c.elements == 1
        return dict(
            loss=each.mean(),
            global_loss=lg.mean(),
            local_loss=ll.mean(),
            per_atom=each,
            hydrogen_loss=each[hm].mean() if hm.any() else each.sum() * 0,
            heavy_loss=each[~hm].mean() if (~hm).any() else each.sum() * 0,
            timesteps=timesteps,
            noisy_coordinates=noisy,
        )

    @torch.no_grad()
    def sample(
        self,
        condition,
        *,
        steps=None,
        seed=0,
        initial_noise=None,
        eta=1.0,
        step_lr=1e-6,
        w_global=0.2,
        clip_global=1000.0,
        clip_local=None,
        return_trajectory=False,
        sample_seeds=None,
    ):
        """Authors' generalized/Langevin-capped sampler, full schedule by default.

        Short runs explicitly respace the ENTIRE schedule down to t=0, unlike
        upstream's last-n-timesteps shortcut. No GT/ligand coordinates accepted.
        No position clipping, H completion, optimization or geometry templates.
        """
        c = condition
        total = len(self.alphas)
        steps = total if steps is None else steps
        if not 2 <= steps <= total or not 0 <= eta <= 1 or step_lr <= 0:
            raise ValueError("Invalid sampler settings")
        gen = torch.Generator(device=c.elements.device).manual_seed(seed)
        if sample_seeds is not None:
            counts = c.counts.tolist()
            if len(sample_seeds) != len(counts):
                raise ValueError("One independent seed is required per complex")
            generators = [torch.Generator(device=c.elements.device).manual_seed(int(s)) for s in sample_seeds]

        def draw_noise():
            if sample_seeds is None:
                return torch.randn(
                    (len(c.elements), 3),
                    device=c.elements.device,
                    dtype=next(self.parameters()).dtype,
                    generator=gen,
                )
            return torch.cat(
                [
                    torch.randn(
                        (n, 3), device=c.elements.device, dtype=next(self.parameters()).dtype, generator=g
                    )
                    for n, g in zip(counts, generators)
                ]
            )

        if initial_noise is None:
            initial_noise = draw_noise()
        if initial_noise.shape != (len(c.elements), 3) or not torch.isfinite(initial_noise).all():
            raise ValueError("Invalid noise")
        sigmas = ((1 - self.alphas) / self.alphas).sqrt()
        pos = center(initial_noise * sigmas[-1], c)
        seq = torch.linspace(total - 1, 0, steps).round().long().tolist()
        trace = [pos.cpu().clone()] if return_trajectory else None
        training = self.training
        self.eval()
        try:
            for t, next_t in zip(seq, seq[1:] + [-1]):
                out = self(c, pos)
                local = out["local"]
                gl = ~local
                vg = eq_transform(out["global_score"][gl], pos, out["edges"][:, gl], out["distance"][gl])
                vl = eq_transform(out["local_score"], pos, out["edges"][:, local], out["distance"][local])

                def clip(v, bound):
                    return (
                        v
                        if bound is None
                        else v * (bound / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1)
                    )

                direction = clip(vl, clip_local) + w_global * clip(vg, clip_global)
                a = self.alphas[t]
                an = self.alphas[next_t] if next_t >= 0 else a.new_tensor(1.0)
                c1 = eta * ((1 - a / an) * (1 - an) / (1 - a)).clamp_min(0).sqrt()
                c2 = ((1 - an) - c1.square()).clamp_min(0).sqrt()
                step_pos = torch.minimum(step_lr * sigmas[t] / 0.01**2, 5 * (sigmas[t] - c2 / an.sqrt()))
                step_noise = torch.minimum((2 * step_lr * (sigmas[t] / 0.01) ** 2).sqrt(), 3 * c1 / an.sqrt())
                noise = draw_noise()
                pos = center(pos + step_pos * direction + step_noise * noise, c)
                if not torch.isfinite(pos).all():
                    raise FloatingPointError(f"Nonfinite sample at t={t}")
                if trace is not None:
                    trace.append(pos.cpu().clone())
        finally:
            self.train(training)
        return dict(
            coordinates=pos,
            timesteps=seq,
            trajectory=trace,
            sampler="upstream_generalized_capped",
            respaced=steps != total,
        )
