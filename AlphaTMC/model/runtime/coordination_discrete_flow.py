"""Integer coordination CTMC with MASK paths and homolytic reconstruction.

q_i=(covalent_order, ligand_to_metal, metal_to_ligand). A joint category
preserves directionality with mutually exclusive L/Z categories. MASK is not no-bond.
Only mononuclear complexes are supported in this first implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
import torch
from torch.nn import functional as F

from .constants import TM_SET


# Eight tuples after sigma B-H L-only correction, found in TRAIN ONLY.
DEFAULT_STATES = (
    (0, 0, 0),
    (1, 0, 0),
    (2, 0, 0),
    (3, 0, 0),
    (0, 1, 0),
    (0, 2, 0),
    (0, 3, 0),
    (0, 0, 2),
)


@dataclass(frozen=True)
class CoordinationVocabulary:
    states: tuple[tuple[int, int, int], ...] = DEFAULT_STATES

    def __post_init__(self):
        if not self.states or self.states[0] != (0, 0, 0):
            raise ValueError("Category zero must be no coordination")
        if len(set(self.states)) != len(self.states):
            raise ValueError("Duplicate coordination category")
        if any(min(q) < 0 or (q[0] > 0 and (q[1] > 0 or q[2] > 0)) for q in self.states):
            raise ValueError("Invalid or overlapping covalent/directional category")

    @property
    def mask_id(self):
        return len(self.states)

    def table(self, device=None):
        # MASK instantiates no edge; its epistemic status is carried separately.
        return torch.tensor((*self.states, (0, 0, 0)), device=device, dtype=torch.long)

    def encode_target(self, be: dict) -> torch.Tensor:
        b = np.asarray(be["B"], dtype=np.int64)
        counted = b * np.asarray(be["electron_count_mask"], dtype=np.int64)
        metals = [i for i, symbol in enumerate(be["E"]) if symbol in TM_SET]
        if len(metals) != 1:
            raise ValueError("Expected exactly one metal")
        m = metals[0]
        lookup = {q: i for i, q in enumerate(self.states)}
        result = torch.full((len(b),), self.mask_id, dtype=torch.long)
        for i in range(len(b)):
            if i == m:
                continue
            if counted[m, i] != counted[i, m]:
                raise ValueError("Asymmetric counted metal-ligand covalency")
            c = int(counted[m, i])
            q = (c, int(b[i, m]) - c, int(b[m, i]) - c)
            if q not in lookup:
                raise ValueError(f"Unknown coordination tuple {q}; do not silently collapse it")
            result[i] = lookup[q]
        return result


def sample_mask_path(target, candidate_mask, time, mask_id, *, generator=None):
    """Independent conditional MASK mixture, p(revealed)=t.

    Independence is conditional on the *joint* endpoint. The learned posterior
    for one position sees the full graph and all currently revealed positions.
    """
    time = time.reshape(-1, 1)
    if bool(((time < 0) | (time > 1)).any()):
        raise ValueError("Path time outside [0,1]")
    revealed = torch.rand(target.shape, device=target.device, generator=generator) < time
    return torch.where(revealed & candidate_mask, target, mask_id)


def posterior_loss(logits, target, current, candidate_mask, mask_id):
    """Unweighted conditional posterior CE, averaged per graph over P sites.

    No class reweighting: that would change the posterior used by CTMC rates.
    Resolved positions have deterministic endpoints and do not train a head.
    """
    active = candidate_mask & (current == mask_id)
    safe_target = target.masked_fill(~candidate_mask, 0)
    ce = F.cross_entropy(logits.float().transpose(1, 2), safe_target, reduction="none")
    return ((ce * active).sum(1) / candidate_mask.sum(1).clamp_min(1)).mean()


def instantiate(masked_be, states, metal_index, candidate_mask, vocabulary):
    """Reconstruct an integer BE matrix; MASK has zero instantiated edges.

    This is an algebraic generative state, not a physical reaction intermediate.
    Every covalent unit consumes one electron from each endpoint diagonal.
    """
    if states.shape != candidate_mask.shape or masked_be.shape[:2] != states.shape:
        raise ValueError("Inconsistent coordination/matrix shapes")
    table = vocabulary.table(states.device)
    c, l, z = (table[states] * candidate_mask[..., None]).unbind(-1)
    n = states.shape[1]
    rows = torch.arange(len(states), device=states.device)
    cols = torch.arange(n, device=states.device)
    diagonal = masked_be.diagonal(dim1=-2, dim2=-1).clone() - c
    diagonal[rows, metal_index] -= c.sum(1)
    if bool((diagonal < 0).any()):
        raise ValueError("Coordination state exceeds homolytic electron budget")
    matrix = masked_be.clone()
    matrix[rows[:, None], metal_index[:, None], cols[None]] = torch.where(
        candidate_mask, (c + z).to(matrix.dtype), matrix[rows, metal_index]
    )
    matrix[rows[:, None], cols[None], metal_index[:, None]] = torch.where(
        candidate_mask, (c + l).to(matrix.dtype), matrix[rows, :, metal_index]
    )
    matrix[:, cols, cols] = diagonal
    return matrix


def feasible_categories(masked_be, states, metal_index, candidate_mask, vocabulary):
    """Local nonnegative-diagonal constraint for a single sequential replacement.

    This does not enforce octets or a chosen coordination number. Screening
    approximate model probabilities changes the learned sampling dynamics;
    it is not claimed to be an exact unconstrained posterior sampler.
    """
    table = vocabulary.table(states.device)
    covalent = table[states, 0] * candidate_mask
    current_total = covalent.sum(1)
    rows = torch.arange(len(states), device=states.device)
    budget = masked_be[rows, metal_index, metal_index]
    metal_available = budget[:, None] - current_total[:, None] + covalent
    atom_available = masked_be.diagonal(dim1=-2, dim2=-1)
    required = table[: vocabulary.mask_id, 0]
    return (
        (required[None, None] <= metal_available[..., None])
        & (required[None, None] <= atom_available[..., None])
        & candidate_mask[..., None]
    )


def jump_rates(time: float, masked_sites: int, resolved_sites: int, gamma: float):
    if not 0 <= time < 1 or gamma < 0 or not math.isfinite(gamma):
        raise ValueError("Invalid time or corrector strength")
    return 1 / (1 - time) + gamma * time, gamma * (1 - time)


def integrated_hazard(start, end, masked_sites, resolved_sites, gamma):
    if not 0 <= start <= end < 1:
        raise ValueError("Hazard integration requires 0 <= start <= end < 1")
    delta = end - start
    square_half = delta * (start + end) / 2
    unmask = masked_sites * (math.log1p(-start) - math.log1p(-end)) if masked_sites else 0.0
    return unmask + gamma * (masked_sites * square_half + resolved_sites * (delta - square_half))


@torch.no_grad()
def sample_ctmc(
    predict: Callable,
    masked_be,
    metal_index,
    candidate_mask,
    vocabulary,
    *,
    seed=0,
    gamma=0.0,
    max_events=10000,
    return_trajectory=False,
):
    """Event-driven, one-complex CTMC with optional balanced re-masking.

    predict(states[B,N], time[B]) -> endpoint logits[B,N,K]. Its closure may
    cache static conditioning. Event time uses the exact integrated total
    hazard (constant gamma); posterior is recomputed after every jump.
    No tau-leaping, parallel conflicting jumps, or intermediate rounding.
    Rates are normalized over locally feasible endpoint categories.
    """
    if masked_be.shape[0] != 1 or candidate_mask.shape[0] != 1:
        raise ValueError("Event-driven sampler currently accepts one complex")
    if gamma < 0 or not math.isfinite(gamma):
        raise ValueError("gamma must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    device = masked_be.device
    states = torch.full(candidate_mask.shape, vocabulary.mask_id, device=device, dtype=torch.long)
    time, events, remasks, terminal_completions = 0.0, 0, 0, 0
    screened_mass = 0.0
    limit = math.nextafter(1.0, 0.0)
    trajectory = [(0.0, states.cpu().clone())] if return_trajectory else []
    sites = candidate_mask[0].nonzero().flatten().cpu().tolist()
    while time < limit:
        if events >= max_events:
            raise RuntimeError("CTMC event limit reached; no silent partial output")
        unresolved = [i for i in sites if int(states[0, i]) == vocabulary.mask_id]
        resolved = [i for i in sites if int(states[0, i]) != vocabulary.mask_id]
        if not unresolved and gamma == 0:
            break
        draw = float(rng.exponential())
        hazard = integrated_hazard(time, limit, len(unresolved), len(resolved), gamma)
        if draw > hazard:
            # No more representable events before 1. Only floating-point tail
            # completion remains if an unresolved token survives this limit.
            break
        lo, hi = time, limit
        for _ in range(64):
            mid = (lo + hi) / 2
            if mid == hi or mid == lo:
                break
            if integrated_hazard(time, mid, len(unresolved), len(resolved), gamma) < draw:
                lo = mid
            else:
                hi = mid
        time = hi
        forward, backward = jump_rates(time, len(unresolved), len(resolved), gamma)
        mass_forward, mass_backward = len(unresolved) * forward, len(resolved) * backward
        if float(rng.random()) * (mass_forward + mass_backward) < mass_forward:
            site = int(rng.choice(unresolved))
            choose = True
        else:
            site = int(rng.choice(resolved))
            states[0, site] = vocabulary.mask_id
            remasks += 1
            choose = False
        if choose:
            logits = predict(states, torch.tensor([time], device=device, dtype=torch.float32))[
                0, site
            ].float()
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite posterior logits")
            legal = feasible_categories(masked_be, states, metal_index, candidate_mask, vocabulary)[0, site]
            screened_mass += float(logits.softmax(-1)[~legal].sum())
            probs = logits.masked_fill(~legal, -torch.inf).softmax(-1).double().cpu().numpy()
            probs /= probs.sum()
            states[0, site] = int(rng.choice(vocabulary.mask_id, p=probs))
        events += 1
        if return_trajectory:
            trajectory.append((time, states.cpu().clone()))
    # Numerically negligible endpoint tail: resolve sequentially, refreshing
    # the posterior and budget each time, and explicitly report its use.
    for site in sites:
        if int(states[0, site]) != vocabulary.mask_id:
            continue
        logits = predict(states, torch.tensor([1.0], device=device))[0, site].float()
        legal = feasible_categories(masked_be, states, metal_index, candidate_mask, vocabulary)[0, site]
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite terminal posterior")
        probs = logits.masked_fill(~legal, -torch.inf).softmax(-1).double().cpu().numpy()
        probs /= probs.sum()
        states[0, site] = int(rng.choice(vocabulary.mask_id, p=probs))
        terminal_completions += 1
        if return_trajectory:
            trajectory.append((1.0, states.cpu().clone()))
    matrix = instantiate(masked_be, states, metal_index, candidate_mask, vocabulary)
    return {
        "states": states,
        "B": matrix,
        "events": events,
        "remasks": remasks,
        "terminal_completions": terminal_completions,
        "screened_probability_mass_sum": screened_mass,
        "trajectory": trajectory,
    }
