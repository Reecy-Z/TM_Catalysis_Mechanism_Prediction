"""Concentration-resolved SO(3) matrix-Fisher integrals, float64 teacher only.

Uses the same one-dimensional integral as the legacy author implementation,
with x=sin(theta)^2, Gauss-Legendre integration and accurate scaled Bessel I0.
The exponentially suppressed tail a*x>64 is omitted (absolute integrand bound).
One SVD supplies both log partition and rotation mean.
"""

from functools import lru_cache
import numpy as np
import torch

VERSION = "theta_legendre256_i0e_tail64_v1"


@lru_cache(maxsize=16)
def _grid(points, device):
    x, w = np.polynomial.legendre.leggauss(points)
    return (
        torch.tensor((x + 1) / 2, device=device, dtype=torch.float64),
        torch.tensor(w / 2, device=device, dtype=torch.float64),
    )


def _moments(first, second, third, points=256):
    a = 2 * (first + third).clamp_min(0)
    grid, weights = _grid(points, str(first.device))
    upper = torch.asin(torch.sqrt((64 / a.clamp_min(64)).clamp_max(1)))
    # Resolve Bessel boundary layers even for nearly degenerate negative-sign
    # singular values, where the exponential alone does not localize the mass.
    left = (8 / torch.sqrt(1 + (second - third).abs())).clamp_max(torch.pi / 2)
    right = (8 / torch.sqrt(1 + (second + third).abs())).clamp_max(torch.pi / 2)
    boundaries = torch.stack(
        (
            torch.zeros_like(upper),
            torch.minimum(left, upper / 2),
            torch.maximum(upper - right, upper / 2),
            upper,
        ),
        -1,
    )
    lo = boundaries[..., :-1]
    width = boundaries[..., 1:] - lo
    theta = (lo[..., None] + width[..., None] * grid).flatten(-2)
    integration_weights = (width[..., None] * weights).flatten(-2)
    x = theta.sin().square()
    mass = (
        torch.special.i0e((second - third)[..., None] * x)
        * torch.special.i0e((second + third)[..., None] * (1 - x))
        * torch.exp(-a[..., None] * x)
        * torch.sin(2 * theta)
        * integration_weights
    )
    denom = mass.sum(-1)
    expected_x = (mass * x).sum(-1) / denom
    return denom, 1 - 2 * expected_x


@torch.no_grad()
def rotation_statistics(f, points=256):
    f = f.double()
    u, s, vh = torch.linalg.svd(f, full_matrices=False)
    sign = torch.linalg.det(u @ vh).sign()
    a, b, c = s[..., 0], s[..., 1], s[..., 2] * sign
    first = torch.stack((a, b, c), -1)
    second = torch.stack((b, a, a), -1)
    third = torch.stack((c, c, b), -1)
    denominator, gradient = _moments(first, second, third, points)
    gradient = gradient * torch.stack((torch.ones_like(sign), torch.ones_like(sign), sign), -1)
    mean = (u * gradient[..., None, :]) @ vh
    log_partition = a + b + c + torch.log(denominator[..., 0])
    return log_partition, mean
