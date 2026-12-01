"""Paired categorical MASK and isotropic SO(3) flow paths and joint sampler."""

from __future__ import annotations

import math
import numpy as np
import torch

from .coordination_discrete_flow import (
    sample_mask_path,
    posterior_loss,
    feasible_categories,
    instantiate,
)
from .isotropic_so3_flow import isotropic_so3_interpolant
from .learned_prior_fm import center_masked, endpoint_mse
from .so3_endpoint import teacher_target


@torch.no_grad()
def sample_joint_training_state(batch, vocabulary, *, max_time=0.999, points=256):
    mask = batch["atom_mask"]
    time = torch.rand(len(mask), device=mask.device) * max_time
    prior = center_masked(torch.randn(*mask.shape, 3, device=mask.device), mask)
    target = center_masked(batch["target_coordinates"].float(), mask)
    coordinates, velocity = isotropic_so3_interpolant(prior, target, time, mask, points=points)
    states = sample_mask_path(batch["target_states"], batch["candidate_mask"], time, vocabulary.mask_id)
    endpoint = teacher_target(coordinates, velocity, time, mask, "endpoint")
    return states, coordinates, time, endpoint


def joint_loss(output, batch, states, endpoint_target, vocabulary, *, endpoint_weight=1.0):
    ce = posterior_loss(
        output["logits"], batch["target_states"], states, batch["candidate_mask"], vocabulary.mask_id
    )
    mse = endpoint_mse(output["endpoint"].float(), endpoint_target.float(), batch["atom_mask"])
    return ce + endpoint_weight * mse, ce, mse


@torch.no_grad()
def sample_joint(
    model,
    inputs,
    ring_metadata,
    *,
    steps=50,
    seed=20261005,
    bf16=True,
    keep_trajectory=False,
    keep_joint_trace=False,
    initial_states=None,
):
    """One complex: exact MASK event times and Euler coordinate substeps.

    A/B is cached. Each jump samples one site and its class at the event's
    CURRENT coordinates; electrons are screened sequentially. Coordinates are
    continuous at jumps. Euler error is controlled by the coordinate grid.
    This uses approximate learned rates with local feasibility filtering.
    """
    mask = inputs["atom_mask"]
    if len(mask) != 1 or steps < 1:
        raise ValueError("Single-complex sampler requires positive steps")
    device = mask.device
    vocabulary = model.vocabulary
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    x = center_masked(torch.randn(*mask.shape, 3, device=device, generator=generator), mask)
    q = torch.full_like(inputs["elements"], vocabulary.mask_id)
    if initial_states is not None:
        q = torch.as_tensor(initial_states, device=device, dtype=q.dtype).clone()
        if q.shape != inputs["elements"].shape or bool(((q < 0) | (q > vocabulary.mask_id)).any()):
            raise ValueError("Invalid initial coordination states")
        q = q.masked_fill(~inputs["candidate_mask"], vocabulary.mask_id)
        instantiate(inputs["masked_be"], q, inputs["metal_index"], inputs["candidate_mask"], vocabulary)
    unresolved = (inputs["candidate_mask"][0] & (q[0] == vocabulary.mask_id)).nonzero().flatten().tolist()
    model.eval()
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda")
    with torch.autocast(**amp):
        cache = model.encode_chemistry(**inputs, ring_metadata=ring_metadata)
    time = 0.0
    event = 1 - math.exp(-float(rng.exponential()) / len(unresolved)) if unresolved else math.inf
    grid_index = 1
    evaluations = jumps = 0
    trajectory = [x[0].cpu().numpy()] if keep_trajectory else None
    joint_trace = [] if keep_joint_trace else None

    def record_trace():
        if keep_joint_trace:
            joint_trace.append(
                dict(
                    time=float(time),
                    coordinates=x[0].cpu().numpy().copy(),
                    states=q[0].cpu().numpy().copy(),
                    jumps=jumps,
                )
            )

    record_trace()
    while time < 1:
        next_time = min(grid_index / steps, event, 1.0)
        t = torch.tensor([time], device=device)
        with torch.autocast(**amp):
            y = model.forward_with_conditioning(cache, q, x, t)["endpoint"].float()
        if not bool(torch.isfinite(y).all()):
            raise FloatingPointError("Nonfinite joint endpoint during sampling")
        x = center_masked(x + (next_time - time) * (y - x) / (1 - time), mask)
        evaluations += 1
        time = next_time
        if event <= time and unresolved:
            # Rounding can place an exponentially late event at t=1. Resolve
            # it using the last representable valid network time.
            t = torch.tensor([min(time, 1 - 1e-7)], device=device)
            with torch.autocast(**amp):
                logits = model.forward_with_conditioning(cache, q, x, t, return_endpoint=False)["logits"]
            evaluations += 1
            site = unresolved.pop(int(rng.integers(len(unresolved))))
            allowed = feasible_categories(
                inputs["masked_be"], q, inputs["metal_index"], inputs["candidate_mask"], vocabulary
            )[0, site]
            probability = logits[0, site].float().masked_fill(~allowed, -torch.inf).softmax(-1)
            if not bool(torch.isfinite(probability).all()):
                raise FloatingPointError("Invalid categorical posterior")
            probabilities = probability.cpu().double().numpy()
            probabilities /= probabilities.sum()
            q[0, site] = int(rng.choice(vocabulary.mask_id, p=probabilities))
            jumps += 1
            event = (
                1 - (1 - time) * math.exp(-float(rng.exponential()) / len(unresolved))
                if unresolved
                else math.inf
            )
        if grid_index / steps <= time:
            if keep_trajectory:
                trajectory.append(x[0].cpu().numpy())
            grid_index += 1
        record_trace()
    if unresolved:
        raise RuntimeError("Unresolved categories at sampler endpoint")
    matrix = instantiate(inputs["masked_be"], q, inputs["metal_index"], inputs["candidate_mask"], vocabulary)
    return dict(
        coordinates=x,
        states=q,
        tmc_be=matrix,
        trajectory=trajectory,
        joint_trace=joint_trace,
        evaluations=evaluations,
        jumps=jumps,
    )
