"""Causal edit sequence with EditTMC's per-prefix atom and atom-pair AC embeddings."""

from dataclasses import asdict
import torch
from torch import nn
from torch.nn import functional as F

from .edit_sequence_flow import EditSequenceFlow, _pair_index
from .editwise_stage_c import EditwiseGeometryActor
from .connectivity_geometry_actor import GeometryMemoryRead, ReactantGeometryEncoder
from .runtime.tmc_be_hierarchical_flow import _pair_mask
from .runtime.causal_edit_graph import initial_draft, contacts, snapshot, pack_snapshots, token_action
from .runtime.edit_sequence_tokens import SLOTS, MASK, STOP


class DraftEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        actor = EditwiseGeometryActor(cfg)
        for name in (
            "element_embedding",
            "draft_node",
            "budget_node",
            "charge_projection",
            "atom_norm",
            "draft_pair",
            "budget_pair",
            "dynamic_pair_norm",
            "edit_difference",
        ):
            setattr(self, name, getattr(actor, name))

    def forward(self, inputs, packed):
        nodes, indices, features, deltas, budget, slots = packed
        row = slots[:, 0]
        h = self.element_embedding(inputs["elements"][row]) + self.draft_node(nodes)
        h = h + self.budget_node(budget)[:, None]
        h = self.atom_norm(
            h + self.charge_projection(inputs["total_charge"][row].float()[:, None, None] / 16)
        )
        # Pair(0) is identical for all unlisted valid pairs of a graph.
        zero = features.new_zeros((1, 13))
        z = self.dynamic_pair_norm(self.draft_pair(torch.cat((zero, features)).float()))
        relative = z[1:] - z[:1] + self.edit_difference(deltas.float())
        base = z[:1] + self.budget_pair(budget)
        return h, base, relative


class CausalGraphEditSequence(EditSequenceFlow):
    def __init__(
        self, config=None, width=128, heads=4, layers=2, *, causal_prefix=True, reactant_geometry=False
    ):
        if not causal_prefix:
            raise ValueError("Current graph conditioning requires causal prefixes")
        super().__init__(config, width, heads, layers, causal_prefix=True)
        cfg = self.reactant_encoder.config
        self.draft_encoder = DraftEncoder(cfg)
        self.graph_atom = nn.Linear(cfg.node_dim + cfg.pair_dim, width)
        self.graph_context = nn.Linear(2 * width, width)
        self.graph_site_query = nn.Linear(width, width)
        self.graph_edge_score = nn.Linear(cfg.pair_dim, STOP, bias=False)
        self.use_reactant_geometry = reactant_geometry
        if reactant_geometry:
            self.r_geometry_encoder = ReactantGeometryEncoder(asdict(cfg))
            self.geometry_read = GeometryMemoryRead(cfg.pair_dim)
            self.geometry_to_atom = nn.Linear(cfg.pair_dim, width, bias=False)

    def condition(self, inputs):
        if not self.use_reactant_geometry:
            return super().condition(inputs)
        chemistry = dict(inputs)
        distance = chemistry.pop("r_distance")
        known = chemistry.pop("r_distance_known")
        encoded = self.reactant_encoder(chemistry)
        mask = chemistry["atom_mask"]
        valid = _pair_mask(mask)
        geometry = self.r_geometry_encoder(distance, known, mask)
        fused = self.geometry_read(encoded.pair, geometry, known, valid)
        # Expose the geometry update to operation/STOP cross-attention as well as site scores.
        delta = (fused - encoded.pair) * valid[..., None]
        summary = delta.sum(2) / valid.sum(2).clamp_min(1)[..., None]
        atoms = self.atom_projection(encoded.node) + self.geometry_to_atom(summary)
        return self.build_edit_memory(chemistry, atoms, fused)

    def graph_features(self, inputs, packed):
        _, indices, _, _, _, slots = packed
        rows, positions = slots.T
        h, base, relative = self.draft_encoder(inputs, packed)
        g, i, j = indices.T
        num, n, _ = h.shape
        mask = inputs["atom_mask"][rows]
        counts = mask.sum(-1)
        # Mean outgoing pair embedding per atom, including the unlisted pairs.
        incident = relative.new_zeros(num * n, relative.shape[-1])
        incident = incident.index_add(0, g * n + i, relative)
        incident = base[:, None] + incident.reshape(num, n, -1) / (counts - 1).clamp_min(1)[:, None, None]
        nodes = self.graph_atom(torch.cat((h, incident), dim=-1))
        mean = (nodes * mask[..., None]).sum(1) / counts[:, None]
        metal = nodes[torch.arange(num, device=h.device), inputs["metal_index"][rows]]
        context = self.graph_context(torch.cat((mean, metal), dim=-1))
        seq = context.new_zeros((len(inputs["elements"]), SLOTS, context.size(-1)))
        seq[rows, positions] = context
        return seq, nodes, self.graph_edge_score(relative), indices, slots

    def graph_site_scores(self, hidden, op, memory, graph):
        _, nodes, edge_scores, indices, slots = graph
        rows, positions = slots.T
        g, i, j = indices.T
        query = self.graph_site_query(hidden[rows, positions])
        per_atom = (nodes * query[:, None]).sum(-1).float() * (nodes.size(-1) ** -0.5)
        score = per_atom[:, memory.first] + per_atom[:, memory.second]
        n = nodes.shape[1]
        a, b = torch.minimum(i, j), torch.maximum(i, j)
        pair = a * (2 * n - a - 1) // 2 + b - a - 1
        kind = op[rows, positions].clamp_max(STOP - 1)
        # Symmetrize the direct pair contribution at the unordered site.
        direct = edge_scores[torch.arange(len(g), device=g.device), kind[g]].float() * 0.5
        return score.reshape(-1).index_add(0, g * score.size(1) + pair, direct).reshape_as(score)

    def forward(self, inputs, current, time=None):
        inputs = dict(inputs)
        packed = inputs.pop("prefix_graphs")
        memory = self.condition(inputs)
        graph = self.graph_features(inputs, packed)
        hidden, logits = self.decode(memory, current, None, graph_context=graph[0])
        return memory, hidden, logits, graph

    def loss(self, inputs, target, *, time=None, generator=None):
        memory, hidden, logits, graph = self(inputs, target)
        op = target[..., 0]
        rows, positions = graph[-1].T
        labels = op[rows, positions]
        operation_loss = F.cross_entropy(logits[rows, positions], labels, reduction="sum")
        site = self.site_logits(memory, hidden, op)[rows, positions] + self.graph_site_scores(
            hidden, op, memory, graph
        )
        edits = labels < STOP
        site_loss = F.cross_entropy(
            site[edits],
            _pair_index(target[rows[edits], positions[edits]], memory.atoms.size(1)),
            reduction="sum",
        )
        return (operation_loss + site_loss) / op.numel()

    @torch.no_grad()
    def sample(self, inputs, *, source, decoding="greedy-left-to-right", generator=None):
        """Unassisted greedy predictions. First illegal action terminates with a miss."""
        if decoding != "greedy-left-to-right" or len(inputs["elements"]) != 1:
            raise ValueError("Expected greedy decoding for a single live reactant")
        memory = self.condition(inputs)
        draft = initial_draft(source)
        reference = contacts(draft)
        metal = int(inputs["metal_index"][0])
        device = memory.atoms.device
        history = torch.full((1, SLOTS, 3), -1, dtype=torch.long, device=device)
        history[..., 0] = MASK
        context = memory.atoms.new_zeros((1, SLOTS, memory.atoms.size(-1)))
        actions = []
        for step in range(SLOTS):
            packed = pack_snapshots([(0, step, snapshot(draft, reference))], source.n_atoms, device)
            graph = self.graph_features(inputs, packed)
            context[:, step] = graph[0][:, step]
            hidden, logits = self.decode(memory, history, None, graph_context=context)
            op = logits[:, step].argmax(-1)
            history[0, step, 0] = op[0]
            if int(op[0]) < STOP:
                site = self.site_logits(memory, hidden[:, step : step + 1], op[:, None])[0, 0]
                extra = self.graph_site_scores(hidden, history[..., 0], memory, graph)
                choice = (site + extra[0]).argmax()
                history[0, step, 1] = memory.first[choice]
                history[0, step, 2] = memory.second[choice]
            action = token_action(history[0, step].tolist(), metal)
            actions.append(action.to_dict())
            try:
                draft.apply(action)
            except ValueError as error:
                return actions, str(error)
            if draft.done:
                return actions, None
        raise RuntimeError("Six edits must terminate the rollout")
