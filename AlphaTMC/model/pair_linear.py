"""Equivalent node/pair affine evaluation without expanded node concatenation.

No new parameters or checkpoint names. Runtime opt-in only, so unrelated older
models retain their previous kernels. BF16 partial GEMMs accumulate in FP32
before one output cast; FP32 differences are ordinary summation roundoff.
"""

import torch
from torch.nn import functional as F


def factorized_node_pair_mlp(network, node, pair, indices=None):
    d = node.shape[-1]
    linear = network[0]
    if linear.in_features != 2 * d + pair.shape[-1]:
        raise ValueError("Unexpected node/pair affine widths")
    left = F.linear(node, linear.weight[:, :d])
    right = F.linear(node, linear.weight[:, d : 2 * d])
    if indices is None:
        left = left[:, :, None]
        right = right[:, None]
    else:
        batch, i, j = indices
        left = left[batch, i]
        right = right[batch, j]
        pair = pair[batch, i, j]
    edge = F.linear(pair, linear.weight[:, 2 * d :], linear.bias)
    if edge.dtype in (torch.bfloat16, torch.float16):
        value = (left.float() + right.float() + edge.float()).to(edge.dtype)
    else:
        value = left + right + edge
    for layer in list(network)[1:]:
        value = layer(value)
    return value
