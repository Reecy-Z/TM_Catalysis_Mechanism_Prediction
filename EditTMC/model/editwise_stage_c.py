"""Six independent graph-edit decisions conditioned on one immutable reactant."""

from copy import deepcopy


from torch import nn

from .connectivity_geometry_actor import GeometryConnectivityActorCritic, GeometryMemoryRead
from .connectivity_rl_state import EDIT_KINDS, KINDS


class EditwiseGeometryActor(GeometryConnectivityActorCritic):
    @property
    def edit_kinds(self):
        return EDIT_KINDS if self.config.edittmc_compact_edit_kinds else KINDS

    architecture_version = "connection_edittmc_geometry_one_block_per_edit_v1"
    use_stage_b_pair = True
    contact_channels = (0, 5, 6, 7, 8, 9, 10)

    def __init__(self, config=None):
        super().__init__(config)
        depth = len(self.stage_c.blocks)
        if depth != 6 or self.config.edittmc_stage_c_film:
            raise ValueError("Editwise EditTMC uses six independent blocks without FiLM")
        self.stage_c.conditioners = None
        p = self.config.pair_dim
        self.pair_gates = nn.ModuleList(nn.Linear(2 * p, p) for _ in range(depth))
        self.pair_projections = nn.ModuleList(nn.Linear(p, p, bias=False) for _ in range(depth))
        self.action_geometry = nn.ModuleList(GeometryMemoryRead(p) for _ in range(depth))
        if self.config.edittmc_edit_difference:
            self.edit_difference = nn.Linear(len(self.contact_channels), p, bias=False)
        if self.config.edittmc_carry_gate:
            d = self.config.node_dim
            self.node_carry_gates = nn.ModuleList(nn.Linear(2 * d, d) for _ in range(depth - 1))
            self.pair_carry_gates = nn.ModuleList(nn.Linear(2 * p, p) for _ in range(depth - 1))
        # The existing unit-aware readout operates on these modules by name.
        names = (
            "ordinary_candidate",
            "unit_candidate",
            "candidate_kind",
            "candidate_type_pool",
            "stop_head",
            "location_head",
            "value_head",
        )
        head = nn.ModuleDict({name: getattr(self, name) for name in names})
        for name in names:
            delattr(self, name)
        head.value_head.requires_grad_(False)
        self.edit_heads = nn.ModuleList([head] + [deepcopy(head) for _ in range(depth - 1)])
