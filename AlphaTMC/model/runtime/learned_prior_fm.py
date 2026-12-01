"""Straight conditional FM with a fixed sampled start and a rotated GT endpoint."""

import torch


def endpoint_mse(prediction, target, mask):
    """Unweighted in time; sum xyz, mean atoms, then mean complexes."""
    return (((prediction - target).square().sum(-1) * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()


def endpoint_velocity(endpoint, x, t):
    """Endpoint ODE conversion; caller must never evaluate at t=1."""
    return (endpoint - x) / (1 - t[:, None, None])


def center_masked(x, mask):
    w = mask[..., None].to(x.dtype)
    return (x - (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(1)) * w


@torch.no_grad()
def align_to_reference(moving, reference, mask):
    """Center both structures and apply a proper Kabsch rotation to moving."""
    a = center_masked(moving, mask)
    b = center_masked(reference, mask)
    u, _, vh = torch.linalg.svd(a.double().transpose(1, 2) @ b.double())
    fix = torch.ones((len(a), 3), device=a.device, dtype=torch.float64)
    fix[:, -1] = torch.linalg.det(u @ vh)
    rotation = (u @ torch.diag_embed(fix) @ vh).to(a.dtype)
    return a @ rotation, rotation


def align_gt_to_start(x0, gt, mask):
    """Rotate GT onto the sampled start for the historical aligned path."""
    return align_to_reference(gt, x0, mask)


@torch.no_grad()
def conditional_path(x0, gt, t, mask):
    x0 = center_masked(x0, mask)
    target, _ = align_gt_to_start(x0, gt, mask)
    velocity = target - x0
    return x0 + t[:, None, None] * velocity, velocity, target
