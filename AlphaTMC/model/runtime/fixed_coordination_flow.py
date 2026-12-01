"""Fixed-coordination flow paths and sampling for explicit-H structures."""

import torch
from .isotropic_so3_flow import haar_rotations, isotropic_linear_endpoint, isotropic_so3_interpolant
from .learned_prior_fm import align_to_reference, center_masked, endpoint_mse
from .so3_endpoint import teacher_target

SAMPLED_ENDPOINT_VERSION = "haar_sampled_endpoint_v1"
LINEAR_VELOCITY_VERSION = "haar_linear_velocity_v1"
KABSCH_ENDPOINT_VERSION = "kabsch_noise_to_gt_endpoint_v1"


@torch.no_grad()
def sample_fixed_training_state(
    batch, vocabulary, *, max_time=0.999, points=256, target_type="kabsch_endpoint"
):
    mask = batch["atom_mask"]
    states = batch["known_states"]
    if bool(((states == vocabulary.mask_id) & batch["candidate_mask"]).any()):
        raise ValueError("Fixed-coordinate training requires complete known coordination")
    time = torch.rand(len(mask), device=mask.device) * max_time
    prior = center_masked(torch.randn(*mask.shape, 3, device=mask.device), mask)
    target = center_masked(batch["target_coordinates"].float(), mask)
    if target_type in ("so3_average_velocity", "kabsch_velocity"):
        # Use the same RNG stream for both treatments, including future batches.
        endpoint_rotation = haar_rotations(len(mask), mask.device)
        augmentation = haar_rotations(len(mask), mask.device)
        if target_type == "so3_average_velocity":
            coordinates, velocity = isotropic_so3_interpolant(
                prior, target, time, mask, rotations=endpoint_rotation, points=points
            )
        else:
            aligned_prior, _ = align_to_reference(prior, target, mask)
            velocity = target - aligned_prior
            coordinates = aligned_prior + time[:, None, None] * velocity
        coordinates = (coordinates.double() @ augmentation).float()
        supervision = (velocity.double() @ augmentation).float()
    elif target_type == "so3_average":
        coordinates, velocity = isotropic_so3_interpolant(prior, target, time, mask, points=points)
        supervision = teacher_target(coordinates, velocity, time, mask, "endpoint")
    elif target_type in ("haar_sampled", "linear_velocity"):
        coordinates, endpoint = isotropic_linear_endpoint(prior, target, time, mask)
        supervision = center_masked(endpoint - prior if target_type == "linear_velocity" else endpoint, mask)
    elif target_type == "kabsch_endpoint":
        aligned_prior, _ = align_to_reference(prior, target, mask)
        coordinates = aligned_prior + time[:, None, None] * (target - aligned_prior)
        supervision = target
    else:
        raise ValueError(f"Unknown coordinate target: {target_type}")
    return states.clone(), coordinates, time, supervision


def fixed_coordinate_loss(output, endpoint_target, atom_mask):
    return endpoint_mse(output["endpoint"].float(), endpoint_target.float(), atom_mask)


def fixed_velocity_loss(output, velocity_target, atom_mask):
    return endpoint_mse(output["velocity"].float(), velocity_target.float(), atom_mask)


@torch.no_grad()
def sample_fixed_coordinates(
    model, inputs, ring_metadata, *, steps=50, seed=20261005, bf16=False, initial_noise=None, on_frame=None
):
    """Integrate from centered noise, optionally reporting (step, coordinates) from step 0."""
    if steps < 1:
        raise ValueError("Coordinate sampling requires positive steps")
    mask = inputs["atom_mask"]
    device = mask.device
    generator = torch.Generator(device=device).manual_seed(seed)
    if initial_noise is None:
        initial_noise = torch.randn(*mask.shape, 3, device=device, generator=generator)
    elif initial_noise.shape != (*mask.shape, 3) or initial_noise.device != device:
        raise ValueError("Initial noise must match the padded atom coordinates and device")
    x = center_masked(initial_noise, mask)
    if on_frame is not None:
        on_frame(0, x)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda")
    model.eval()
    with torch.autocast(**amp):
        cache = model.encode_chemistry(**inputs, ring_metadata=ring_metadata)
    for index in range(steps):
        time = index / steps
        t = torch.full((len(mask),), time, device=device)
        with torch.autocast(**amp):
            prediction = model.forward_with_conditioning(cache, coordinates=x, time=t)
        if "velocity" in prediction:
            delta = (1 / steps) * prediction["velocity"].float()
        else:
            delta = (1 / steps) * (prediction["endpoint"].float() - x) / (1 - time)
        if not torch.isfinite(delta).all():
            raise FloatingPointError(f"Nonfinite coordinate update at sampling step {index}")
        x = center_masked(x + delta, mask)
        if on_frame is not None:
            on_frame(index + 1, x)
    return x
