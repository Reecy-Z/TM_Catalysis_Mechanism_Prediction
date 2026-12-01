"""v12: coordination units interact inside C and condition operation types.

Chemical action domains and terminal validation remain in ConnectionDraft.
Local donor sites are appended from current graph edges; occupancy, validity,
candidate masks and unit tokens are rebuilt from each current draft. No hidden
persistent neural tokens.
"""

from dataclasses import dataclass, replace
import math

import numpy as np
import torch
from torch import nn

from .connectivity_actor_critic import ConnectivityActorCritic
from .connectivity_rl_state import KINDS, STOP
from .connectivity_policy_distribution import HierarchicalActionDistribution, metal_action_mask


@dataclass
class UnitState:
    token: torch.Tensor
    members: torch.Tensor
    receptors: torch.Tensor
    mask: torch.Tensor
    kinds: torch.Tensor
    metadata: torch.Tensor
    edges: torch.Tensor  # b, unit, i, j; only original unit-internal edges
    catalogs: list


def unit_state_from_drafts(drafts, h, kinds_vocab=KINDS, *, ring_context=False):
    """Batch small incidence matrices once per forward, not once per C layer."""
    b, n, dim = h.shape
    catalogs = [d.actions() if kinds_vocab == KINDS else d.edit_actions() for d in drafts]
    # Keep the editable sites first: the location head indexes this prefix.
    # Context-only tokens participate in Stage C messages to members and metal.
    sites_by_row = [catalog.sites for catalog in catalogs]
    if ring_context and "ring_pi" not in kinds_vocab:
        kinds_vocab = (*kinds_vocab, "ring_pi")
        sites_by_row = [
            tuple(sites) + tuple(s for s in draft.sites if s.kind == "ring_pi")
            for sites, draft in zip(sites_by_row, drafts)
        ]
    u = max(1, max(map(len, sites_by_row)))
    members = np.zeros((b, u, n), dtype=bool)
    receptors = np.zeros_like(members)
    mask = np.zeros((b, u), dtype=bool)
    kinds = np.zeros((b, u), dtype=np.int64)
    metadata = np.zeros((b, u, 6), dtype=np.float32)
    edges = []
    for row, (draft, catalog) in enumerate(zip(drafts, catalogs)):
        eligible = {(a.kind, a.atoms, a.verb) for a in draft.site_actions() if a.kind in catalog.kinds}
        adjacency = draft.adjacency()
        bound = {draft.sites[i] for i in draft.bound_sites}
        for k, site in enumerate(sites_by_row[row]):
            intact = all(adjacency[i, j] for i, j in site.internal_edges)
            mask[row, k] = intact
            members[row, k, list(site.atoms)] = intact
            receptors[row, k, site.metal] = intact
            kinds[row, k] = kinds_vocab.index(site.kind)
            address = (*site.atoms, site.metal)
            metadata[row, k] = [
                site in bound,
                (site.kind, address, "ADD") in eligible,
                (site.kind, address, "REMOVE") in eligible,
                intact,
                adjacency[list(site.atoms), site.metal].mean(),
                len(site.atoms) / 8,
            ]
            if intact:
                edges.extend((row, k, i, j) for i, j in site.internal_edges)
    tensor = lambda x: torch.as_tensor(x, device=h.device)
    return UnitState(
        h.new_zeros((b, u, dim)),
        tensor(members),
        tensor(receptors),
        tensor(mask),
        tensor(kinds),
        tensor(metadata),
        tensor(np.asarray(edges, dtype=np.int64).reshape(-1, 4)),
        catalogs,
    )


class UnitInteraction(nn.Module):
    """Member/interface/internal-pair -> unit -> members AND receptor.

    Unit-to-atom attention is separately normalized for membership and receptor
    roles. Thus many ring candidates do not simply sum a larger message onto a
    metal. Q/K and reductions use FP32; linear layers follow neural autocast.
    """

    def __init__(self, d, p, num_kinds=len(KINDS)):
        super().__init__()
        self.kind = nn.Embedding(num_kinds, 16)
        width = 3 * d + 3 * p + 22
        self.update = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d), nn.SiLU(), nn.Linear(d, d))
        self.unit_norm = nn.LayerNorm(d)
        self.atom_norm = nn.LayerNorm(d)
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.member_value = nn.Linear(d, d, bias=False)
        self.metal_value = nn.Linear(d, d, bias=False)

    def forward(self, h, pair, state):
        b, u, n = state.members.shape
        with torch.autocast(device_type=h.device.type, enabled=False):
            members = state.members.float()
            weights = members / members.sum(-1, keepdim=True).clamp_min(1)
            receptors = state.receptors.float()
            atom_mean = torch.einsum("bun,bnd->bud", weights, h.float())
            metal = torch.einsum("bun,bnd->bud", receptors, h.float())
            # One metal per complex. Gathering its row/column avoids an U*N*N
            # tensor when a complex has many potential X-H units.
            metal_index = receptors.sum(1).argmax(-1)
            batch = torch.arange(b, device=h.device)
            outgoing = torch.einsum("bun,bnp->bup", weights, pair[batch, :, metal_index].float())
            incoming = torch.einsum("bun,bnp->bup", weights, pair[batch, metal_index, :].float())
            internal = pair.new_zeros((b * u, pair.shape[-1]), dtype=torch.float32)
            count = pair.new_zeros((b * u, 1), dtype=torch.float32)
            if len(state.edges):
                bi, ui, i, j = state.edges.T
                internal = internal.index_add(
                    0, bi * u + ui, (pair[bi, i, j].float() + pair[bi, j, i].float()) / 2
                )
                count = count.index_add(0, bi * u + ui, count.new_ones((len(bi), 1)))
            internal = (internal / count.clamp_min(1)).reshape(b, u, -1)
            features = torch.cat(
                (
                    state.token.float(),
                    atom_mean,
                    metal,
                    outgoing,
                    incoming,
                    internal,
                    self.kind(state.kinds).float(),
                    state.metadata.float(),
                ),
                -1,
            )
        token = self.unit_norm(state.token + self.update(features)) * state.mask[..., None]
        query, key = self.query(h), self.key(token)
        with torch.autocast(device_type=h.device.type, enabled=False):
            q = torch.nn.functional.normalize(query.float(), dim=-1, eps=1e-6)
            k = torch.nn.functional.normalize(key.float(), dim=-1, eps=1e-6)
            logits = torch.einsum("bnd,bud->bnu", q, k) * math.sqrt(h.shape[-1])

            def attention(incidence):
                allowed = incidence.transpose(1, 2)
                weights = logits.masked_fill(~allowed, -1e4).softmax(-1) * allowed
                return weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)

            member_attention, receptor_attention = attention(state.members), attention(state.receptors)
        member_value, metal_value = self.member_value(token), self.metal_value(token)
        with torch.autocast(device_type=h.device.type, enabled=False):
            message = torch.einsum("bnu,bud->bnd", member_attention, member_value.float()) + torch.einsum(
                "bnu,bud->bnd", receptor_attention, metal_value.float()
            )
        affected = (state.members | state.receptors).any(1)[..., None]
        # Empty or invalid units do not change unrelated/padded atoms.
        h = torch.where(affected, self.atom_norm(h + message.to(h.dtype)), h)
        return h, replace(state, token=token)


class CandidateTypePool(nn.Module):
    """Normalized candidate attention per operation, without a log-count bonus."""

    def __init__(self, global_dim, d, num_operations=2 * len(KINDS)):
        super().__init__()
        self.query = nn.Parameter(torch.randn(num_operations, d) / math.sqrt(d))
        self.type_embedding = nn.Embedding(num_operations, d)
        self.head = nn.Sequential(
            nn.LayerNorm(global_dim + 2 * d), nn.Linear(global_dim + 2 * d, d), nn.SiLU(), nn.Linear(d, 1)
        )

    def forward(self, pooled, features, groups):
        values, summaries = [], []
        for g in range(len(self.query)):
            candidates = features[groups == g]
            if len(candidates):
                attention = (
                    (candidates.float() * self.query[g].float()).sum(-1) / math.sqrt(candidates.shape[-1])
                ).softmax(0)
                summary = (attention[:, None] * candidates.float()).sum(0)
            else:
                summary = features.new_zeros(self.query.shape[-1], dtype=torch.float32)
            summaries.append(summary)
            f = torch.cat((pooled, summary, self.type_embedding.weight[g].float()))
            values.append(self.head(f).reshape(()))
        return torch.stack(values), torch.stack(summaries)


class UnitAwareConnectivityActorCritic(ConnectivityActorCritic):
    architecture_version = "connection_draft_ppo_unit_interaction_candidate_type_v12"
    edit_kinds = KINDS

    def __init__(self, config=None):
        super().__init__(config)
        d, p = self.config.node_dim, self.config.pair_dim
        # Legacy readouts are intentionally removed: no unused parameters in PPO.
        for name in ("unit_head", "site_head", "ordinary_head", "operation_type_head", "action_kind"):
            delattr(self, name)
        num_operations = 2 * len(self.edit_kinds)
        self.ring_context = self.config.edittmc_ring_context and "ring_pi" not in self.edit_kinds
        num_site_kinds = len(self.edit_kinds) + int(self.ring_context)
        self.stage_c.unit_blocks = nn.ModuleList(
            [UnitInteraction(d, p, num_site_kinds) for _ in self.stage_c.blocks]
        )
        self.ordinary_candidate = nn.Sequential(nn.LayerNorm(2 * p), nn.Linear(2 * p, d), nn.SiLU())
        self.unit_candidate = nn.Sequential(
            nn.LayerNorm(3 * d + 2 * p), nn.Linear(3 * d + 2 * p, d), nn.SiLU()
        )
        self.candidate_kind = nn.Embedding(num_operations, d)
        self.location_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.candidate_type_pool = CandidateTypePool(d + p, d, num_operations)

    def run_dynamic_stack(self, drafts, h, pair, mask, **kwargs):
        state = unit_state_from_drafts(drafts, h, self.edit_kinds, ring_context=self.ring_context)
        return self.stage_c(h, pair, mask, unit_state=state, **kwargs)

    def readout_batch(self, drafts, features):
        h, pair, state = features
        b = len(drafts)
        with torch.autocast(device_type=h.device.type, enabled=False):
            weights = state.members.float() / state.members.sum(-1, keepdim=True).clamp_min(1)
            member = torch.einsum("bun,bnd->bud", weights, h.float())
            metal = torch.einsum("bun,bnd->bud", state.receptors.float(), h.float())
            index = state.receptors.sum(1).argmax(-1)
            batch = torch.arange(b, device=h.device)
            outgoing = torch.einsum("bun,bnp->bup", weights, pair[batch, :, index].float())
            incoming = torch.einsum("bun,bnp->bup", weights, pair[batch, index, :].float())
            unit_features = torch.cat((state.token.float(), member, metal, outgoing, incoming), -1)
        # Compute all unit candidates in one batch, rather than issuing one
        # device gather and backward scatter per site per sample.
        unit_candidates = self.unit_candidate(unit_features)
        return [
            self.unit_readout(
                d,
                h[k, : d.source.n_atoms],
                pair[k, : d.source.n_atoms, : d.source.n_atoms],
                state.token[k],
                unit_candidates[k],
                state.catalogs[k],
            )
            for k, d in enumerate(drafts)
        ]

    def unit_readout(self, draft, h, pair, tokens, unit_candidates, actions):
        n = len(h)
        valid = ~torch.eye(n, device=h.device, dtype=torch.bool)
        pooled = torch.cat(
            (h.float().mean(0), pair.float()[valid].mean(0) if n > 1 else pair.float().sum((0, 1)) * 0)
        )
        table = actions.table
        rows = table[table[:, 0] >= 0]
        groups = torch.as_tensor(2 * rows[:, 0] + rows[:, 1], device=h.device, dtype=torch.long)
        candidate_ids = []
        lookup = {(s.kind, tuple(s.atoms), s.metal): i for i, s in enumerate(draft.sites)}
        for row in rows:
            kind, verb, i, j, a = map(int, row)
            if kind == 0:
                # Ordinary candidates are vectorized below; unit sets are small.
                continue
            if KINDS[kind] == "ring_pi":
                site_id = i
            else:
                site_id = lookup[(KINDS[kind], tuple(sorted((i, j))), a)]
            candidate_ids.append(site_id)
        ordinary = rows[rows[:, 0] == 0]
        parts = []
        if len(ordinary):
            ids = torch.as_tensor(ordinary[:, 2:4], device=h.device, dtype=torch.long)
            i, j = ids.T
            f = torch.cat((pair[i, j] + pair[j, i], (pair[i, j] - pair[j, i]).abs()), -1)
            parts.append(self.ordinary_candidate(f))
        if candidate_ids:
            parts.append(unit_candidates[torch.as_tensor(candidate_ids, device=h.device, dtype=torch.long)])
        # ActionCatalog guarantees kind-major order, with ordinary first.
        features = torch.cat(parts).float() if parts else h.new_zeros((0, h.shape[-1]), dtype=torch.float32)
        features = features + self.candidate_kind(groups).float()
        type_scores, summaries = self.candidate_type_pool(pooled, features, groups)
        type_logits = torch.cat((self.stop_head(pooled).reshape(1), type_scores))
        logits = torch.cat(
            (
                pooled.new_zeros(int(draft.action_allowed(STOP))),
                self.location_head(features).float().squeeze(-1),
            )
        )
        return dict(
            actions=actions,
            distribution=HierarchicalActionDistribution(
                type_logits,
                logits,
                table,
                metal_mask=(
                    None
                    if self.metal_sampling_fraction is None
                    else metal_action_mask(table, draft.source.symbols)
                ),
                metal_fraction=self.metal_sampling_fraction,
            ),
            value=self.value_head(pooled).float().squeeze(-1),
            node=h,
            pair=pair,
            unit=tokens[: len(draft.sites)],
            candidate_summary=summaries,
            type_logits=type_logits,
        )


class DepthConditionedConnectivityActorCritic(UnitAwareConnectivityActorCritic):
    """v13: minimum rollout depth is an explicit dynamic policy/value condition.

    Default evaluation still creates min_edits=1 drafts. Training depth quotas
    belong to the collector, never to model.train()/eval() mode or hidden RNG.
    """

    architecture_version = "connection_draft_ppo_unit_interaction_depth_conditioned_v13"
    supports_min_edit_condition = True

    def __init__(self, config=None):
        super().__init__(config)
        self.budget_node = nn.Linear(4, self.config.node_dim)
        self.budget_pair = nn.Linear(4, self.config.pair_dim)

    def budget_features(self, drafts, device):
        return torch.tensor(
            [
                [d.edits / 6, (6 - d.edits) / 6, d.min_edits / 6, max(d.min_edits - d.edits, 0) / 6]
                for d in drafts
            ],
            device=device,
        )


class EffectiveDepthConnectivityActorCritic(DepthConditionedConnectivityActorCritic):
    """v14: legal-replay effective depth conditions policy/value and STOP masking."""

    architecture_version = "connection_draft_ppo_legal_replay_effective_depth_v14"
    uses_effective_edits = True

    def __init__(self, config=None):
        super().__init__(config)
        self.budget_node = nn.Linear(6, self.config.node_dim)
        self.budget_pair = nn.Linear(6, self.config.pair_dim)

    def budget_features(self, drafts, device):
        if any(not d.use_effective_edits for d in drafts):
            raise ValueError("v14 requires effective-edit states for rollout and PPO")
        counts = [d.effective_edit_count() for d in drafts]
        return torch.tensor(
            [
                [
                    d.edits / 6,
                    (6 - d.edits) / 6,
                    d.min_edits / 6,
                    k / 6,
                    max(d.min_edits - k, 0) / 6,
                    (d.edits - k) / 6,
                ]
                for d, k in zip(drafts, counts)
            ],
            device=device,
        )


class ExactDepthConnectivityActorCritic(EffectiveDepthConnectivityActorCritic):
    """v15: explicit target/effective/remaining embeddings for exact-depth groups.

    A/B remains depth-independent. Conditions enter dynamic node/pair features,
    hence both unit interactions and type/location heads. Zero residual outputs
    preserve EditTMC initialization; the new projections learn before embeddings do.
    """

    architecture_version = "connection_draft_grpo_exact_effective_depth_v15"
    supports_exact_edit_condition = True

    def __init__(self, config=None):
        super().__init__(config)
        self.target_depth_embedding = nn.Embedding(7, 32)
        self.effective_depth_embedding = nn.Embedding(7, 32)
        self.remaining_budget_embedding = nn.Embedding(7, 32)
        self.depth_mlp = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.depth_node_projection = nn.Linear(64, self.config.node_dim)
        self.depth_pair_projection = nn.Linear(64, self.config.pair_dim)
        for layer in (self.depth_node_projection, self.depth_pair_projection):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.metal_sampling_fraction = None

    def budget_features(self, drafts, device):
        # Keep the pretrained min=1 EditTMC branch unchanged. The target condition
        # is learned by the dedicated embedding residual, not an unseen EditTMC input.
        if any(not d.use_effective_edits for d in drafts):
            raise ValueError("Exact-depth actor requires effective-edit states")
        counts = [d.effective_edit_count() for d in drafts]
        return torch.tensor(
            [
                [d.edits / 6, (6 - d.edits) / 6, 1 / 6, k / 6, max(1 - k, 0) / 6, (d.edits - k) / 6]
                for d, k in zip(drafts, counts)
            ],
            device=device,
        )

    def depth_indices(self, drafts, device):
        return torch.tensor(
            [
                [d.target_effective_edits or d.min_edits, d.effective_edit_count(), d.max_edits - d.edits]
                for d in drafts
            ],
            device=device,
            dtype=torch.long,
        )

    def budget_embeddings(self, drafts, device):
        node, pair = super().budget_embeddings(drafts, device)
        target, effective, remaining = self.depth_indices(drafts, device).unbind(-1)
        context = self.depth_mlp(
            torch.cat(
                (
                    self.target_depth_embedding(target),
                    self.effective_depth_embedding(effective),
                    self.remaining_budget_embedding(remaining),
                ),
                -1,
            )
        )
        return node + self.depth_node_projection(context), pair + self.depth_pair_projection(context)

    def load_legacy_actor(self, state_dict):
        """Explicit weight-only migration; never silently load old optimizer state."""
        expected = {
            k
            for k in self.state_dict()
            if k.startswith(
                (
                    "target_depth_embedding.",
                    "effective_depth_embedding.",
                    "remaining_budget_embedding.",
                    "depth_mlp.",
                    "depth_node_projection.",
                    "depth_pair_projection.",
                )
            )
        }
        own = self.state_dict()
        if set(state_dict) != set(own) - expected or any(
            own[k].shape != v.shape for k, v in state_dict.items()
        ):
            raise ValueError("Legacy actor does not exactly match the v14 backbone")
        result = self.load_state_dict(state_dict, strict=False)
        assert set(result.missing_keys) == expected and not result.unexpected_keys
        return sorted(expected)
