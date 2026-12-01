"""Learnable label-free ring-shape anchor for a provisional endpoint.

The module predicts scalar precision and scalar external-context weights.  It
does not maintain a learned vector state, consult GT coordinates, or use an
aromatic / saturated ring label.  Ring incidence and connected components are
prepared on the CPU in graph metadata; forward contains no topology discovery,
tensor-to-CPU conversion, or data-dependent Python branching.

For every ring r, Q removes translation and affine height (rigid plane tilt),
and N selects the normal of a plane inferred from the provisional endpoint.
The Cartesian anchor uses atoms outside that ring:

    M_i = centroid(y_r) + mean_{j outside r} w_ij * (x_t,j - centroid(x_t,r)).

Signed w_ij are invariant learned scalars.  There is no additive identity skip
from an individual provisional ring-normal residual into M.  The joint readout
minimizes

    .5 ||z-y||^2 + .5 sum_r lambda_r confidence_r ||Q_r (z_r-M_r) N_r||^2.

Thus legitimate nonzero normal shape can be retained.  This is a coordinate
parameterization and uses the existing endpoint supervision, not an additional
loss.  It does not by itself guarantee a contracting full nonlinear Jacobian:
the anchor, precision and inferred plane also depend on the input state.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_ATOM_GEOMETRY_DIM = 5
_RING_GEOMETRY_DIM = 11
_TIME_DIM = 3


def _gather_ring_atoms(values: Tensor, indices: Tensor) -> Tensor:
    """[B,N,D] + [B,R,M] -> [B,R,M,D], using only device indexing."""
    batch, atoms, width = values.shape
    rings, size = indices.shape[1:]
    gathered = values.gather(
        1, indices.reshape(batch, rings * size)[..., None].expand(batch, rings * size, width)
    )
    return gathered.reshape(batch, rings, size, width)


def _normal_ring_geometry(
    y: Tensor,
    atom_mask: Tensor,
    ring_mask: Tensor,
    gap_regularization: float,
    ridge_regularization: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Vectorized sign-free normal and affine-residual operators.

    The isolated minimum covariance eigenspace is obtained from adj(C-lambda I)
    rather than eigenvectors, so repeated tangent eigenvalues (regular benzene)
    do not introduce an arbitrary differentiable frame.  Near-isotropic,
    collapsed or collinear geometry smoothly disables the penalty.
    """
    valid = atom_mask.to(y.dtype)
    count = valid.sum(-1).clamp_min(1.0)
    centroid = (y * valid[..., None]).sum(-2) / count[..., None]
    centered = (y - centroid[..., None, :]) * valid[..., None]
    covariance = centered.transpose(-2, -1) @ centered / count[..., None, None]
    covariance = (covariance + covariance.transpose(-2, -1)) * 0.5
    eigenvalues = torch.linalg.eigvalsh(covariance)
    identity3 = torch.eye(3, dtype=y.dtype, device=y.device)
    shifted = covariance - eigenvalues[..., :1, None] * identity3
    trace = shifted.diagonal(dim1=-2, dim2=-1).sum(-1)
    square = shifted @ shifted
    second_invariant = (trace.square() - square.diagonal(dim1=-2, dim2=-1).sum(-1)) * 0.5
    adjugate = square - trace[..., None, None] * shifted + second_invariant[..., None, None] * identity3
    adjugate = (adjugate + adjugate.transpose(-2, -1)) * 0.5
    scale = covariance.diagonal(dim1=-2, dim2=-1).sum(-1) + 1.0
    denominator = second_invariant.square() + (gap_regularization * scale).pow(4)
    confidence = second_invariant.square() / denominator
    confidence = confidence * ring_mask.to(y.dtype)
    normal = adjugate @ adjugate / denominator[..., None, None]
    normal = (normal + normal.transpose(-2, -1)) * 0.5
    normal = normal * ring_mask[..., None, None].to(y.dtype)
    tangent = centered @ (identity3 - normal)
    metric = tangent.transpose(-2, -1) @ tangent / count[..., None, None]
    ridge = ridge_regularization * scale
    metric = (
        metric + ridge[..., None, None] * normal + (ridge * (1.0 - confidence))[..., None, None] * identity3
    )
    metric = (metric + metric.transpose(-2, -1)) * 0.5
    fitted = tangent @ torch.linalg.solve(metric, tangent.transpose(-2, -1)) / count[..., None, None]
    centering = torch.diag_embed(valid) - valid[..., :, None] * valid[..., None, :] / count[..., None, None]
    residual = centering - fitted
    residual = (residual + residual.transpose(-2, -1)) * 0.5
    return residual, normal, confidence, centroid, centered, eigenvalues


def solve_ring_shape_components(
    yraw: Tensor,
    ring_Q: Tensor,
    ring_N: Tensor,
    confidence: Tensor,
    strengths: Tensor,
    anchors: Tensor,
    graph_metadata: dict[str, Tensor],
    *,
    return_aux: bool = False,
) -> Tensor | tuple[Tensor, dict[str, Any]]:
    """Exact joint SPD solves in topology-defined component-size buckets.

    All arguments except metadata are differentiable.  Q and N may be frozen
    for a fixed-operator test.  Atom-major flattening is used: [atom,x,y,z].
    Padded component slots remain uncoupled identities and never modify atoms.
    """
    batch, atoms, _ = yraw.shape
    rings, size = ring_Q.shape[1:3]
    q_gram = ring_Q.transpose(-2, -1) @ ring_Q
    n_gram = ring_N.transpose(-2, -1) @ ring_N
    local_penalty = torch.einsum("brij,brcd->bricjd", q_gram, n_gram).reshape(
        batch * rings, 3 * size, 3 * size
    )
    local_anchor = anchors.reshape(batch * rings, 3 * size)
    effective = (strengths * confidence).reshape(batch * rings)
    flat_source = yraw.reshape(batch * atoms, 3)
    result = flat_source
    component_aux = []
    xyz = torch.arange(3, dtype=torch.long, device=yraw.device)
    prefix = "ring_shape_component_atoms_"
    for key in sorted(k for k in graph_metadata if k.startswith(prefix)):
        suffix = key[len(prefix) :]
        component_indices = graph_metadata[key]
        component_atom_mask = graph_metadata["ring_shape_component_atom_mask_" + suffix]
        component_rings = graph_metadata["ring_shape_component_rings_" + suffix]
        component_ring_mask = graph_metadata["ring_shape_component_ring_mask_" + suffix]
        local_indices = graph_metadata["ring_shape_component_local_index_" + suffix]
        components, component_size = component_indices.shape
        slots = component_rings.shape[1]
        dimension = 3 * component_size
        gathered_penalty = local_penalty.index_select(0, component_rings.reshape(-1)).reshape(
            components, slots, 3 * size, 3 * size
        )
        weight = effective.index_select(0, component_rings.reshape(-1)).reshape(
            components, slots
        ) * component_ring_mask.to(yraw.dtype)
        gathered_penalty = gathered_penalty * weight[..., None, None]
        dofs = (local_indices[..., None] * 3 + xyz).reshape(components, slots, 3 * size)
        flat_indices = (dofs[..., :, None] * dimension + dofs[..., None, :]).reshape(components, -1)
        penalty = (
            yraw.new_zeros(components, dimension * dimension)
            .scatter_add(1, flat_indices, gathered_penalty.reshape(components, -1))
            .reshape(components, dimension, dimension)
        )
        penalty = (penalty + penalty.transpose(-2, -1)) * 0.5
        precision = torch.eye(dimension, dtype=yraw.dtype, device=yraw.device) + penalty
        source = flat_source.index_select(0, component_indices.reshape(-1)).reshape(components, dimension)
        gathered_anchor = local_anchor.index_select(0, component_rings.reshape(-1)).reshape(
            components, slots, 3 * size
        )
        anchor_rhs = (gathered_penalty @ gathered_anchor[..., None]).squeeze(-1)
        rhs = source + yraw.new_zeros(components, dimension).scatter_add(
            1, dofs.reshape(components, -1), anchor_rhs.reshape(components, -1)
        )
        corrected = (
            torch.linalg.solve(precision, rhs[..., None]).squeeze(-1).reshape(components, component_size, 3)
        )
        delta = (corrected - source.reshape(components, component_size, 3)) * component_atom_mask[
            ..., None
        ].to(yraw.dtype)
        result = result.index_add(0, component_indices.reshape(-1), delta.reshape(-1, 3))
        if return_aux:
            component_aux.append(
                {
                    "indices": component_indices,
                    "atom_mask": component_atom_mask,
                    "ring_indices": component_rings,
                    "ring_mask": component_ring_mask,
                    "precision": precision,
                    "rhs": rhs,
                }
            )
    endpoint = result.reshape(batch, atoms, 3)
    return (endpoint, {"components": component_aux}) if return_aux else endpoint


class RingShapeEndpointReadout(nn.Module):
    """Scalar-feature ring anchor and precision after the geometric decoder."""

    def __init__(
        self,
        node_dim: int,
        pair_dim: int,
        hidden_dim: int = 64,
        initial_strength: float = 0.1,
        gap_regularization: float = 1e-2,
        ridge_regularization: float = 1e-6,
    ) -> None:
        super().__init__()
        if initial_strength <= 0 or gap_regularization <= 0 or ridge_regularization <= 0:
            raise ValueError("initial strength and geometry regularizers must be positive")
        self.node_dim = node_dim
        self.pair_dim = pair_dim
        self.hidden_dim = hidden_dim
        self.initial_strength = initial_strength
        self.gap_regularization = gap_regularization
        self.ridge_regularization = ridge_regularization
        self.static_norm = nn.LayerNorm(node_dim)
        self.dynamic_norm = nn.LayerNorm(node_dim)
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.query_projection = nn.Linear(2 * node_dim, hidden_dim)
        self.context_projection = nn.Linear(2 * node_dim, hidden_dim)
        self.pair_projection = nn.Linear(pair_dim, hidden_dim)
        self.atom_geometry_projection = nn.Linear(_ATOM_GEOMETRY_DIM, hidden_dim)
        self.normal_relation_projection = nn.Linear(1, hidden_dim, bias=False)
        self.time_projection = nn.Linear(_TIME_DIM, hidden_dim)
        self.anchor_coefficients = nn.Linear(hidden_dim, 1)
        self.precision_head = nn.Sequential(
            nn.LayerNorm(2 * node_dim + hidden_dim + _RING_GEOMETRY_DIM + _TIME_DIM),
            nn.Linear(2 * node_dim + hidden_dim + _RING_GEOMETRY_DIM + _TIME_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.normal_(self.anchor_coefficients.weight, std=1e-3)
        nn.init.zeros_(self.anchor_coefficients.bias)
        nn.init.zeros_(self.precision_head[-1].weight)
        nn.init.constant_(self.precision_head[-1].bias, math.log(math.expm1(initial_strength)))

    def _parameter_zero(self) -> Tensor:
        # No-ring ranks still participate in DDP for every new parameter.
        return sum(parameter.reshape(-1)[0] * 0.0 for parameter in self.parameters())

    def forward(
        self,
        yraw: Tensor,
        xt: Tensor,
        static_h: Tensor,
        dynamic_h: Tensor,
        pair: Tensor,
        time: Tensor,
        mask: Tensor,
        graph_metadata: dict[str, Tensor],
        *,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        batch, atoms, _ = yraw.shape
        indices = graph_metadata["ring_shape_index"]
        atom_mask = graph_metadata["ring_shape_atom_mask"]
        ring_mask = graph_metadata["ring_shape_mask"]
        rings, size = indices.shape[1:]
        parameter_zero = self._parameter_zero()
        # This branch reads CPU-prepared dictionary keys, never device values.
        has_components = any(k.startswith("ring_shape_component_atoms_") for k in graph_metadata)
        if not has_components:
            endpoint = yraw + parameter_zero.to(yraw.dtype)
            if not return_aux:
                return endpoint
            return endpoint, {
                "strengths": yraw.new_zeros(batch, rings),
                "confidence": yraw.new_zeros(batch, rings),
                "anchors": yraw.new_zeros(batch, rings, size, 3),
                "residual_projectorQ": yraw.new_zeros(batch, rings, size, size),
                "normal_projectorN": yraw.new_zeros(batch, rings, 3, 3),
                "geometry_features": yraw.new_zeros(batch, rings, _RING_GEOMETRY_DIM),
                "components": [],
            }

        solve_dtype = torch.float64 if yraw.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=yraw.device.type, enabled=False):
            source = yraw.to(solve_dtype)
            current = xt.to(solve_dtype)
            ring_source = _gather_ring_atoms(source, indices)
            ring_current = _gather_ring_atoms(current, indices)
            Q, N, confidence, centroid, centered, eigenvalues = _normal_ring_geometry(
                ring_source,
                atom_mask,
                ring_mask,
                self.gap_regularization,
                self.ridge_regularization,
            )
            valid = atom_mask.to(solve_dtype)
            count = valid.sum(-1).clamp_min(1.0)
            current_centroid = (ring_current * valid[..., None]).sum(-2) / count[..., None]
            current_centered = (ring_current - current_centroid[..., None, :]) * valid[..., None]
            raw_normal = centered @ N
            current_normal = current_centered @ N
            normal_delta = (current_centered - centered) @ N
            radius = ((centered.square().sum(-1) * valid).sum(-1) / count + 1e-8).sqrt()
            current_radius = ((current_centered.square().sum(-1) * valid).sum(-1) / count + 1e-8).sqrt()
            time_value = time.reshape(batch).to(solve_dtype)
            remaining = (1.0 - time_value).clamp_min(1e-4)
            time_features = torch.stack((time_value, remaining, remaining.log()), -1)

            def rms(vectors: Tensor) -> Tensor:
                return ((vectors.square().sum(-1) * valid).sum(-1) / count + 1e-12).sqrt()

            raw_rms, current_rms, delta_rms = rms(raw_normal), rms(current_normal), rms(normal_delta)
            spectrum_scale = eigenvalues.sum(-1) + 1e-8
            scaled_radius = radius * remaining[:, None]
            geometry = torch.stack(
                (
                    torch.tanh(raw_rms / radius),
                    torch.tanh(current_rms / radius),
                    torch.tanh(delta_rms / scaled_radius),
                    torch.tanh(raw_rms / scaled_radius),
                    torch.tanh(current_rms / scaled_radius),
                    radius.log().clamp(-10.0, 10.0),
                    eigenvalues[..., 0] / spectrum_scale,
                    (eigenvalues[..., 1] - eigenvalues[..., 0]) / (spectrum_scale + 1.0),
                    (eigenvalues[..., 2] - eigenvalues[..., 0]) / (spectrum_scale + 1.0),
                    confidence,
                    torch.tanh(radius / current_radius),
                ),
                -1,
            )
            atom_geometry = torch.stack(
                (
                    torch.tanh((current_normal.square().sum(-1) + 1e-12).sqrt() / radius[..., None]),
                    torch.tanh((raw_normal.square().sum(-1) + 1e-12).sqrt() / radius[..., None]),
                    torch.tanh((normal_delta.square().sum(-1) + 1e-12).sqrt() / scaled_radius[..., None]),
                    (centered.square().sum(-1) + 1e-12).sqrt() / radius[..., None],
                    (current_centered.square().sum(-1) + 1e-12).sqrt() / current_radius[..., None],
                ),
                -1,
            )
            external_vectors = current[:, None, :, :] - current_centroid[..., None, :]
            normal_relation = torch.einsum("brmd,brnd->brmn", current_normal, external_vectors)
            normal_relation = torch.tanh(
                normal_relation / (radius.square() * remaining[:, None])[..., None, None]
            )

        feature_dtype = self.query_projection.weight.dtype
        static = self.static_norm(static_h.to(feature_dtype))
        dynamic = self.dynamic_norm(dynamic_h.to(feature_dtype))
        atom_features = torch.cat((static, dynamic), -1)
        query = _gather_ring_atoms(self.query_projection(atom_features), indices)
        context = self.context_projection(atom_features)
        pair_hidden = self.pair_projection(self.pair_norm(pair.to(feature_dtype)))
        gathered_pair = pair_hidden.gather(
            1,
            indices.reshape(batch, rings * size)[..., None, None].expand(
                batch, rings * size, atoms, self.hidden_dim
            ),
        ).reshape(batch, rings, size, atoms, self.hidden_dim)
        combined = (
            query[..., None, :]
            + context[:, None, None, :, :]
            + gathered_pair
            + self.atom_geometry_projection(atom_geometry.to(feature_dtype))[..., None, :]
            + self.normal_relation_projection(normal_relation[..., None].to(feature_dtype))
            + self.time_projection(time_features.to(feature_dtype))[:, None, None, None, :]
        )
        coefficients = torch.tanh(self.anchor_coefficients(torch.tanh(combined)).squeeze(-1))
        incidence = (
            torch.zeros(batch, rings, atoms, dtype=torch.long, device=yraw.device).scatter_add(
                2, indices, atom_mask.to(torch.long)
            )
            > 0
        )
        external_mask = mask[:, None, :].bool() & ~incidence & ring_mask[..., None]
        coefficients = coefficients * external_mask[:, :, None, :].to(coefficients.dtype)
        coefficients = coefficients * atom_mask[..., None].to(coefficients.dtype)
        external_count = external_mask.sum(-1).clamp_min(1).to(solve_dtype)
        with torch.autocast(device_type=yraw.device.type, enabled=False):
            anchor_vectors = (
                torch.einsum("brmn,brnd->brmd", coefficients.to(solve_dtype), external_vectors)
                / external_count[..., None, None]
            )
            anchors = centroid[..., None, :] + anchor_vectors

        pooled_atoms = (_gather_ring_atoms(atom_features, indices) * valid[..., None].to(feature_dtype)).sum(
            -2
        ) / count[..., None].to(feature_dtype)
        ring_pairs = gathered_pair.gather(
            3, indices[:, :, None, :, None].expand(batch, rings, size, size, self.hidden_dim)
        )
        pair_mask = valid[..., :, None] * valid[..., None, :]
        pooled_pairs = (ring_pairs * pair_mask[..., None].to(feature_dtype)).sum((-3, -2)) / count.square()[
            ..., None
        ].to(feature_dtype)
        gate_input = torch.cat(
            (
                pooled_atoms,
                pooled_pairs,
                geometry.to(feature_dtype),
                time_features[:, None, :].expand(batch, rings, _TIME_DIM).to(feature_dtype),
            ),
            -1,
        )
        strengths = F.softplus(self.precision_head(gate_input).squeeze(-1))
        strengths = strengths * ring_mask.to(strengths.dtype)
        with torch.autocast(device_type=yraw.device.type, enabled=False):
            solved = solve_ring_shape_components(
                source,
                Q,
                N,
                confidence,
                strengths.to(solve_dtype),
                anchors,
                graph_metadata,
                return_aux=return_aux,
            )
        if return_aux:
            endpoint, solver_aux = solved
            return endpoint.to(yraw.dtype) + parameter_zero.to(yraw.dtype), {
                "strengths": strengths,
                "confidence": confidence,
                "anchors": anchors,
                "residual_projectorQ": Q,
                "normal_projectorN": N,
                "geometry_features": geometry,
                **solver_aux,
            }
        return solved.to(yraw.dtype) + parameter_zero.to(yraw.dtype)


__all__ = ["RingShapeEndpointReadout", "solve_ring_shape_components"]
