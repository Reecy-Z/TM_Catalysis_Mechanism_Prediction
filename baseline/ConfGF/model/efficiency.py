"""Exact static preparation and bounded-memory batching for ConfGF."""

from dataclasses import dataclass, fields
import torch
from baseline.ConfGF.model.data import static_graph
from baseline.GeoDiff.model.data import GeoDiffCondition, collate_conditions
from baseline.GeoDiff.model.efficiency import PreparedGeoDiffDataset


@dataclass(frozen=True)
class PreparedCondition(GeoDiffCondition):
    noise_indices: torch.Tensor
    noise_size: int


class PreparedConfGFDataset(PreparedGeoDiffDataset):
    """Reuse checked on-disk chemistry; keep sparse graphs in host memory."""

    def __init__(self, cache, split="train"):
        super().__init__(cache, split)
        self.rows = {}

    def __getitem__(self, index):
        if index not in self.rows:
            self.rows[index] = static_graph(super().__getitem__(index))
        return self.rows[index]


def collate_prepared(rows):
    c = collate_conditions(rows)
    graph = c.batch[c.edge_index[0]]
    offset = c.counts.cumsum(0) - c.counts
    start = c.counts.square().cumsum(0) - c.counts.square()
    local = c.edge_index.T - offset[graph, None]
    idx = local.max(-1).values * (local.max(-1).values + 1) + local.min(-1).values + start[graph]
    cond = PreparedCondition(
        **{f.name: getattr(c, f.name) for f in fields(c)},
        noise_indices=idx,
        noise_size=int(c.counts.square().sum()),
    )
    return cond, torch.cat([r["target_coordinates"] for r in rows])


def transfer(c, device=None, pin=False):
    def convert(x):
        if not isinstance(x, torch.Tensor):
            return x
        return x.pin_memory() if pin else x.to(device, non_blocking=True)

    return type(c)(**{f.name: convert(getattr(c, f.name)) for f in fields(c)})


def split_microbatches(indices, costs, cap, edge_budget):
    result, current, cost = [], [], 0
    for i in indices:
        if costs[i] > edge_budget:
            raise ValueError("Edge budget cannot hold one molecule")
        if current and (len(current) == cap or cost + costs[i] > edge_budget):
            result.append(current)
            current, cost = [], 0
        current.append(i)
        cost += costs[i]
    if current:
        result.append(current)
    return result


def partition(indices, costs, world):
    parts, totals = [[] for _ in range(world)], [0] * world
    capacity = (len(indices) + world - 1) // world
    for i in sorted(indices, key=costs.__getitem__, reverse=True):
        available = [r for r in range(world) if len(parts[r]) < capacity]
        r = min(available, key=lambda r: (totals[r], len(parts[r])))
        parts[r].append(i)
        totals[r] += costs[i]
    return parts


def gradients_finite(model):
    values = [p.grad for p in model.parameters() if p.grad is not None]
    return torch.stack([g.detach().abs().max() for g in values]).max().isfinite()


class ScaleInvariantAdam(torch.optim.Adam):
    """Adam with fixed g/epsilon rescaling to avoid FP32 second-moment overflow.

    For s>0, g'=s*g implies m'=s*m and v'=s^2*v. With epsilon'=s*epsilon,
    m'/(sqrt(v')+epsilon') is IDENTICAL to ordinary Adam in real arithmetic.
    The reported/backpropagated objective and gradients are unchanged. Only
    moment units change; checkpoints record the scale for safe restoration.
    No clipping, gradient-dependent scaling, weight decay or AMSGrad is used.
    """

    def __init__(self, params, lr=0.001, *, fused=True, gradient_scale=1e-8):
        self.gradient_scale = gradient_scale
        super().__init__(
            params, lr=lr, betas=(0.9, 0.999), eps=1e-8 * gradient_scale, weight_decay=0.0, fused=fused
        )

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Closures are not used in ConfGF training")
        grads = [p.grad for group in self.param_groups for p in group["params"] if p.grad is not None]
        torch._foreach_mul_(grads, self.gradient_scale)
        try:
            return super().step()
        finally:
            torch._foreach_mul_(grads, 1 / self.gradient_scale)

    def state_dict(self):
        result = super().state_dict()
        result["gradient_scale"] = self.gradient_scale
        return result

    def load_state_dict(self, state_dict):
        if state_dict.get("gradient_scale") != self.gradient_scale:
            raise ValueError("Adam moment scale mismatch")
        return super().load_state_dict(state_dict)
