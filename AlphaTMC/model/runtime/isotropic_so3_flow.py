"""Exact isotropic Gaussian/Haar state sampling and SO(3)-averaged velocity.
No graph covariance or permutation candidates. Uses the established accurate
rotation integral. Input prior/target must be arithmetically centered.
"""

import torch
from .rotation_quadrature import rotation_statistics


def haar_rotations(batch_size, device):
    quat = torch.randn((batch_size, 4), device=device, dtype=torch.float64)
    a, b, c, d = (quat / quat.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (c * c + d * d),
            2 * (b * c - a * d),
            2 * (b * d + a * c),
            2 * (b * c + a * d),
            1 - 2 * (b * b + d * d),
            2 * (c * d - a * b),
            2 * (b * d - a * c),
            2 * (c * d + a * b),
            1 - 2 * (b * b + c * c),
        ),
        dim=-1,
    ).reshape(-1, 3, 3)


def _sample_linear_path(prior, target, t, mask, rotations):
    z = prior.double().masked_fill(~mask[..., None], 0)
    y = target.double().masked_fill(~mask[..., None], 0)
    time = t.double()[:, None, None]
    if rotations is None:
        rotations = haar_rotations(len(y), y.device)
    endpoint = y @ rotations
    x = ((1 - time) * z + time * endpoint).to(prior.dtype).masked_fill(~mask[..., None], 0)
    return x, endpoint, y, time


@torch.no_grad()
def isotropic_linear_endpoint(prior, target, t, mask, rotations=None):
    """Straight Gaussian-to-Haar path with one sampled endpoint as the label."""
    with torch.autocast(device_type=prior.device.type, enabled=False):
        x, endpoint, _, _ = _sample_linear_path(prior, target, t, mask, rotations)
    return x, endpoint.to(prior.dtype)


@torch.no_grad()
def isotropic_so3_interpolant(prior, target, t, mask, rotations=None, points=256):
    with torch.autocast(device_type=prior.device.type, enabled=False):
        x, _, y, time = _sample_linear_path(prior, target, t, mask, rotations)
        x_precise = x.double()
        concentration = time * (y.transpose(-1, -2) @ x_precise) / (1 - time).square()
        _, mean = rotation_statistics(concentration, points)
        velocity = (y @ mean - x_precise) / (1 - time)
        return x, velocity.masked_fill(~mask[..., None], 0).to(prior.dtype)
