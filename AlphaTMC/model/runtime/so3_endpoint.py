"""Effective endpoints of the isotropic SO(3)-averaged teacher."""

from .learned_prior_fm import center_masked


def teacher_target(xt, velocity, time, mask, parameterization):
    if parameterization == "velocity":
        return velocity
    if parameterization == "endpoint":
        # This is a posterior rotational average, not a single aligned GT.
        return center_masked(xt.float() + (1 - time.float())[:, None, None] * velocity.float(), mask).detach()
    raise ValueError(f"Unknown parameterization: {parameterization}")
