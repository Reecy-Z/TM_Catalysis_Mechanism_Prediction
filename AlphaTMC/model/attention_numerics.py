"""Bounded Q/K attention compatible with BF16 neural-network projections."""

import math

import torch


def normalized_qk_logits(q, k, *, eps=1e-3):
    """Return scaled cosine scores for tensors shaped ``(B, N, H, C)``.

    Smooth per-head normalization uses FP32 (FP64 for double inputs), then
    restores the projection dtype. The dot product therefore stays under the
    caller's AMP policy: BF16 under BF16 AMP, FP32 in an FP32 forward. Scores
    are promoted before scaling and before callers add their pair biases.
    The fixed scale is sqrt(C); no learned temperature/state is introduced.
    """
    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2:] != k.shape[2:]:
        raise ValueError("Q and K must have compatible (batch, atoms, heads, width) shapes")
    if eps <= 0:
        raise ValueError("Q/K normalization epsilon must be positive")
    accumulation_dtype = (
        torch.float64 if q.dtype == torch.float64 or k.dtype == torch.float64 else torch.float32
    )
    with torch.autocast(device_type=q.device.type, enabled=False):
        q_precise, k_precise = q.to(accumulation_dtype), k.to(accumulation_dtype)
        q_unit = q_precise / (q_precise.square().sum(-1, keepdim=True) + eps * eps).sqrt()
        k_unit = k_precise / (k_precise.square().sum(-1, keepdim=True) + eps * eps).sqrt()
    scores = torch.einsum("bihc,bjhc->bijh", q_unit.to(q.dtype), k_unit.to(k.dtype))
    with torch.autocast(device_type=q.device.type, enabled=False):
        # Casting normalized vectors to BF16 can round their norms just above
        # one. Clip only this cosine roundoff so the promised bound holds.
        return scores.to(accumulation_dtype).clamp(-1, 1) * math.sqrt(q.shape[-1])
