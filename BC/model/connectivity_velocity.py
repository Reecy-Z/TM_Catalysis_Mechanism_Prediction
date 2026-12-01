"""Continuous velocity of an undirected connectivity graph given a fixed reactant."""

from torch import nn


from .connectivity_geometry_actor import GeometryMemoryRead
from .editwise_stage_c import EditwiseGeometryActor
from .runtime.conservative_joint_endpoint import ConservativeJointEndpoint


class ReactantChemistryEncoder(nn.Module):
    """EditTMC reactant atom and atom-pair representations."""

    use_geometry = False

    # Use EditTMC's original implementation for embedding, ligand pooling and broadcast.
    encode_chemistry = ConservativeJointEndpoint.encode_chemistry
    _assignment = staticmethod(ConservativeJointEndpoint._assignment)
    _lift_nodes = staticmethod(ConservativeJointEndpoint._lift_nodes)
    use_ring_features = EditwiseGeometryActor.use_ring_features

    def __init__(self, config=None):
        super().__init__()
        actor = EditwiseGeometryActor(config)
        actor.use_alphatmc_stage_a()
        self.config = actor.config
        for name in (
            "reactant_embedder",
            "stage_a",
            "stage_b",
            "super_summary",
            "super_pair_projection",
            "broadcast_node",
            "broadcast_pair",
            "static_node_norm",
            "static_pair_norm",
        ):
            setattr(self, name, getattr(actor, name))
        if self.use_geometry:
            self.r_geometry_encoder = actor.r_geometry_encoder
            self.geometry_read = GeometryMemoryRead(self.config.pair_dim)

    def forward(self, inputs):
        return self.encode_chemistry(**inputs)
