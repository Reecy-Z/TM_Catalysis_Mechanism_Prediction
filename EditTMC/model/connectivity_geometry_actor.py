"""Geometry-conditioned EditTMC; current draft owns connectivity, R owns geometry."""

from dataclasses import asdict, replace
import torch
from torch import nn

from .connectivity_unit_actor_critic import EffectiveDepthConnectivityActorCritic
from EditTMC.model.runtime.static_chemical_endpoint import PairBlock
from EditTMC.model.runtime.tmc_be_hierarchical_flow import _pair_mask, _rbf
from .reactant_geometry import pack_reactant_geometry


class ReactantGeometryEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        p = cfg["pair_dim"]
        self.distance_input = nn.Linear(32, p)
        self.distance_blocks = nn.ModuleList([PairBlock(cfg) for _ in range(3)])
        self.distance_norm = nn.LayerNorm(p)
        self.unknown_geometry = nn.Parameter(torch.randn(p) * 0.02)
        self.validity_embedding = nn.Embedding(2, p)

    def forward(self, distance, known, atom_mask):
        valid = _pair_mask(atom_mask)
        known = known & valid
        # torch.where also sanitizes NaN/999 placeholders before nonlinear math.
        with torch.autocast(device_type=distance.device.type, enabled=False):
            safe = torch.where(known, distance.float(), torch.zeros_like(distance.float()))
            radial = _rbf(safe, 32, 12.0)
        geometry = self.distance_input(radial) * known[..., None]
        for block in self.distance_blocks:
            # Mask triangle operands AND output, including projection biases.
            geometry = block(geometry, known)
        geometry = self.distance_norm(geometry) * known[..., None]
        # Missing tokens are added AFTER spatial reasoning; never fake triangles.
        geometry = (
            geometry + (~known)[..., None] * self.unknown_geometry + self.validity_embedding(known.long())
        )
        return geometry * valid[..., None]


class GeometryMemoryRead(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(2 * p + 1), nn.Linear(2 * p + 1, p), nn.SiLU(), nn.Linear(p, p)
        )
        self.projection = nn.Linear(p, p, bias=False)

    def forward(self, pair, geometry, known, valid):
        inputs = torch.cat((pair, geometry, known[..., None].to(pair.dtype)), -1)
        return (pair + self.gate(inputs).sigmoid() * self.projection(geometry)) * valid[..., None]


class GeometryConnectivityActorCritic(EffectiveDepthConnectivityActorCritic):
    architecture_version = "connection_edittmc_R_geometry_masked_triangle3_current_graph_v1"

    def __init__(self, config=None):
        super().__init__(config)
        self.r_geometry_encoder = ReactantGeometryEncoder(asdict(self.config))
        self.stage_c.geometry_readers = nn.ModuleList(
            [GeometryMemoryRead(self.config.pair_dim) for _ in self.stage_c.blocks]
        )

    def source_cache(self, source, *, capture_stage_b=False):
        sources = source if isinstance(source, list) else [source]
        radius = getattr(self, "required_r_edit_radius", None)
        if radius is not None:
            for r in sources:
                scope = getattr(r, "r_edit_scope", None)
                if scope is None or scope.radius_angstrom != radius:
                    raise ValueError(
                        "Checkpoint requires the fixed R editing scope; attach_reactant_edit_scope before constructing drafts"
                    )
        cache = super().source_cache(sources, capture_stage_b=capture_stage_b)
        distance, known = pack_reactant_geometry(sources, cache.atom_mask.shape[1], cache.node.device)
        geometry = self.r_geometry_encoder(distance, known, cache.atom_mask)
        # inputs are sliced/gathered by existing shared-R, greedy and beam paths.
        return replace(cache, inputs={**cache.inputs, "r_geometry": geometry, "r_geometry_known": known})

    def draft_features(self, cache, draft):
        if "r_geometry" not in cache.inputs or "r_geometry_known" not in cache.inputs:
            raise ValueError("Geometry EditTMC cache lost R geometry; rebuild source_cache")
        return super().draft_features(cache, draft)


class GeometryActionConnectivityActorCritic(GeometryConnectivityActorCritic):
    """R geometry explicitly conditions all candidate scores after dynamic C.

    Chemistry masks still come exclusively from the current draft. This is a
    read-only R distance memory, not an estimate of edited product coordinates.
    The returned pair feeds BOTH ordinary and unit candidates and their type
    summaries, including every optimized/batched readout implementation.
    """

    architecture_version = "connection_edittmc_R_geometry_action_read_current_graph_v2"

    def __init__(self, config=None):
        super().__init__(config)
        self.action_geometry_reader = GeometryMemoryRead(self.config.pair_dim)

    def draft_features(self, cache, draft):
        h, pair, units = super().draft_features(cache, draft)
        pair = self.action_geometry_reader(
            pair, cache.inputs["r_geometry"], cache.inputs["r_geometry_known"], _pair_mask(cache.atom_mask)
        )
        return h, pair, units
