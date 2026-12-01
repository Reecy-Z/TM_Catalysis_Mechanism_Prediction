"""A3/B3 source memory + C6 current draft graph; PPO policy and value heads.

No dynamic electron budgets, bond orders, geometry or flow rate. Binding-state
protection masks are explicit inputs. STOP/type precedes the address selection.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from EditTMC.model.runtime.current_graph_jump_flow import CurrentGraphUnitJumpFlow
from EditTMC.model.runtime.tmc_be_hierarchical_flow import _pair_mask
from .connectivity_rl_state import STOP, KINDS
from EditTMC.model.runtime.connectivity_feature_cache import cached_graph_inputs
from AlphaTMC.model.runtime.constants import TM_SET
from .connectivity_policy_distribution import HierarchicalActionDistribution, metal_action_mask


class ConnectivityActorCritic(CurrentGraphUnitJumpFlow):
    architecture_version = "connection_draft_ppo_ab_c_four_types_minimal_aromatic_sites_ilp_orders_v11"

    def __init__(self, config=None):
        super().__init__(config)
        for name in (
            "basic_pair_head",
            "type_head",
            "resource_head",
            "donor_query",
            "acceptor_key",
            "acceptor_pair_bias",
            "occupancy_bias",
            "rate_head",
            "state_node",
            "state_pair",
            "unit_node_encoder",
            "unit_pair_encoder",
            "pair_time_projection",
        ):
            delattr(self, name)
        del self.pair_time_frequencies
        self.action_chunk_size = 65536
        self.checkpoint_action_head = True
        self.action_checkpoint_threshold = 4096
        self.share_source_encoding = True
        self.metal_sampling_fraction = 0.70
        d, p = self.config.node_dim, self.config.pair_dim
        self.draft_node = nn.Sequential(nn.Linear(7, d), nn.SiLU(), nn.Linear(d, d))
        # Binary pair contacts, ordered unit incidence, donor co-membership,
        # protected internal edges and protected metal interfaces stay separate.
        self.draft_pair = nn.Sequential(nn.Linear(13, p), nn.SiLU(), nn.Linear(p, p))
        self.budget_node = nn.Linear(2, d)
        self.budget_pair = nn.Linear(2, p)
        self.action_kind = nn.Embedding(len(KINDS), 16)
        self.ordinary_head = nn.Sequential(
            nn.LayerNorm(2 * p), nn.Linear(2 * p, d), nn.SiLU(), nn.Linear(d, 2)
        )
        # donor pair representation + donor nodes + acceptor + directed contacts
        self.unit_head = nn.Sequential(nn.Linear(2 * d + 5 * p + 16, d), nn.SiLU(), nn.Linear(d, 2))
        # Whole-site score: invariant atom/metal and directed interface summaries.
        self.site_head = nn.Sequential(
            nn.LayerNorm(3 * d + 4 * p + 3), nn.Linear(3 * d + 4 * p + 3, d), nn.SiLU(), nn.Linear(d, 2)
        )
        self.stop_head = nn.Sequential(nn.LayerNorm(d + p), nn.Linear(d + p, d), nn.SiLU(), nn.Linear(d, 1))
        self.value_head = nn.Sequential(nn.LayerNorm(d + p), nn.Linear(d + p, d), nn.SiLU(), nn.Linear(d, 1))
        self.operation_type_head = nn.Sequential(
            nn.LayerNorm(d + p), nn.Linear(d + p, d), nn.SiLU(), nn.Linear(d, 2 * len(KINDS))
        )

    def use_alphatmc_stage_a(self):
        from dataclasses import asdict
        from AlphaTMC.model.blocks import AtomStack
        from AlphaTMC.model.chemical_encoder import ChemicalInputEmbedder, CoordinationNetworkConfig

        # The draft encoder still uses its own element, norm and charge parameters.
        for name in (
            "diagonal_encoder",
            "atom_summary",
            "task_embedding",
            "chem_left",
            "chem_right",
            "covalent_embedding",
            "direction_encoder",
            "chem_pair",
        ):
            delattr(self, name)
        self.reactant_embedder = ChemicalInputEmbedder(
            self.config.node_dim, self.config.pair_dim, CoordinationNetworkConfig.max_be_value
        )
        self.stage_a = AtomStack(asdict(self.config), self.config.atom_layers)
        for attention in self.stage_a.attention:
            attention.factorized_pair_linear = True

    def source_cache(self, source, *, capture_stage_b=False):
        device = next(self.parameters()).device
        sources = source if isinstance(source, list) else [source]
        b = cached_graph_inputs(sources, alphatmc_rings=hasattr(self, "reactant_embedder"))
        inputs = {k: v.to(device) for k, v in b["inputs"].items()}
        topo = {k: v.to(device) for k, v in b["topology"].items()}
        return self.encode_chemistry(**inputs, source_topology=topo, capture_stage_b=capture_stage_b)

    @staticmethod
    def fill_contacts(features, draft):
        """Write ordinary contacts, ordered donations and co-donor counts into a zeroed array."""
        for i, j in draft.ordinary:
            features[i, j, 0] = features[j, i, 0] = 1
        for unit, count in draft.units.items():
            forward, reverse, co_donor = {"pi": (5, 6, 9), "sigma_XH": (7, 8, 10)}[unit.kind]
            for donor in unit.donors:
                features[donor, unit.acceptor, forward] += count
                features[unit.acceptor, donor, reverse] += count
            if len(unit.donors) == 2:
                i, j = unit.donors
                features[i, j, co_donor] += count
                features[j, i, co_donor] += count

    def draft_embeddings(self, cache, draft):
        device = cache.node.device
        drafts = draft if isinstance(draft, list) else [draft]
        b, n = cache.atom_mask.shape
        features = np.zeros((b, n, n, 13), dtype=np.float32)
        adjacency = np.zeros((b, n, n), dtype=bool)
        active = np.zeros((b, n), dtype=np.float32)
        protected = np.zeros((b, n), dtype=np.float32)
        for row, d in enumerate(drafts):
            adjacency[row, : d.source.n_atoms, : d.source.n_atoms] = d.adjacency()
            active[row, list(d.active_atoms)] = 1
            lock, internal, interface = d.protection()
            size = d.source.n_atoms
            protected[row, :size] = lock
            features[row, :size, :size, 11] = internal
            features[row, :size, :size, 12] = interface
            self.fill_contacts(features[row], d)
        features = torch.as_tensor(features, device=device)
        chemical = torch.as_tensor(adjacency, device=device)
        active = torch.as_tensor(active, device=device)
        protected = torch.as_tensor(protected, device=device)
        summary = torch.stack(
            (
                features[..., 0].sum(2) / 8,
                features[..., 1:9:2].sum((2, 3)) / 8,
                features[..., 2:9:2].sum((2, 3)) / 8,
                chemical.sum(2) / 8,
                (chemical.sum(2) == 0).float(),
                active,
                protected,
            ),
            -1,
        )
        budget_node, budget_pair = self.budget_embeddings(drafts, device)
        h = self.atom_norm(
            self.element_embedding(cache.inputs["elements"])
            + self.draft_node(summary)
            + budget_node[:, None]
            + self.charge_projection(cache.inputs["total_charge"].float()[:, None, None] / 16)
        )
        valid = _pair_mask(cache.atom_mask)
        pair = (self.dynamic_pair_norm(self.draft_pair(features)) + budget_pair[:, None, None]) * valid[
            ..., None
        ]
        if "reactant_contacts" in cache.inputs:
            delta = features[..., self.contact_channels] - cache.inputs["reactant_contacts"]
            pair = pair + self.edit_difference(delta) * valid[..., None]
        return h, pair, chemical

    def draft_features(self, cache, draft):
        drafts = draft if isinstance(draft, list) else [draft]
        h, pair, chemical = self.draft_embeddings(cache, drafts)
        condition = None
        if self.stage_c.conditioners is not None:
            condition = self.ligand_metal_condition(h, chemical, drafts, cache.metal_index)
        geometry_kwargs = (
            {
                "source_geometry": cache.inputs["r_geometry"],
                "geometry_known": cache.inputs["r_geometry_known"],
            }
            if "r_geometry" in cache.inputs
            else {}
        )
        return self.run_dynamic_stack(
            drafts,
            h,
            pair,
            cache.atom_mask,
            condition=condition,
            memory=cache.node,
            chemical_edges=chemical,
            **geometry_kwargs,
        )

    @staticmethod
    def ligand_metal_condition(h, adjacency, drafts, metal_index):
        """Pool the current graph for checkpoints trained with ligand–metal FiLM."""
        import networkx as nx

        ligand = torch.zeros_like(h)
        for row, d in enumerate(drafts):
            a = adjacency[row, : d.source.n_atoms, : d.source.n_atoms].copy()
            m = next(i for i, s in enumerate(d.source.symbols) if s in TM_SET)
            a[m, :] = False
            a[:, m] = False
            for group in nx.connected_components(nx.from_numpy_array(a)):
                indices = sorted(group)
                # Explicit expansion also supports deterministic CUDA index_put.
                ligand[row, indices] = h[row, indices].mean(0, keepdim=True).expand(len(indices), -1)
        metal = h[torch.arange(len(drafts), device=h.device), metal_index][:, None].expand_as(h)
        return ligand, metal

    def run_dynamic_stack(self, drafts, h, pair, mask, **kwargs):
        return self.stage_c(h, pair, mask, **kwargs)

    def budget_features(self, drafts, device):
        return torch.tensor([[d.edits / 6, (6 - d.edits) / 6] for d in drafts], device=device)

    def budget_embeddings(self, drafts, device):
        budget = self.budget_features(drafts, device)
        return self.budget_node(budget), self.budget_pair(budget)

    def distributions(self, drafts, cache=None):
        if not drafts or any(d.done for d in drafts):
            raise ValueError("Nonempty live drafts required")
        if cache is None:
            cache = self.cache_for_drafts(drafts)
        return self.readout_batch(drafts, self.draft_features(cache, drafts))

    def cache_for_drafts(self, drafts):
        # clone() shares its immutable source. Deduplicate only identity,
        # never approximate chemistry/equivalence; preserve autograd through gather.
        sources = []
        indices = []
        lookup = {}
        for d in drafts:
            key = id(d.source)
            if key not in lookup:
                lookup[key] = len(sources)
                sources.append(d.source)
            indices.append(lookup[key])
        if not self.share_source_encoding or len(sources) == len(drafts):
            cache = self.source_cache([d.source for d in drafts])
        else:
            unique = self.source_cache(sources)
            ix = torch.tensor(indices, device=unique.node.device)
            cache = unique.select_rows(ix)
        return cache

    def readout_batch(self, drafts, features):
        h, pair = features
        return [
            self._readout(d, h[k, : d.source.n_atoms], pair[k, : d.source.n_atoms, : d.source.n_atoms])
            for k, d in enumerate(drafts)
        ]

    def distribution(self, draft, cache=None):
        return self.distributions([draft], cache)[0]

    def _readout(self, draft, h, pair):
        n = len(h)
        valid = ~torch.eye(n, device=h.device, dtype=torch.bool)
        pooled = torch.cat(
            (h.float().mean(0), pair.float()[valid].mean(0) if n > 1 else pair.float().sum((0, 1)) * 0)
        )
        actions = draft.actions()
        scores = [pooled.new_zeros(int(draft.action_allowed(STOP)))]
        type_logits = torch.cat((self.stop_head(pooled).reshape(1), self.operation_type_head(pooled)))
        table = actions.table
        # Catalog is grouped by kind; gather only one chunk at a time. Never
        # materialize a Python object or autograd view for each candidate.
        for kind_id in range(len(KINDS)):
            rows = table[table[:, 0] == kind_id]
            if KINDS[kind_id] == "ring_pi":
                features = []
                adjacency = draft.adjacency()
                for _, verb, site_index, metal, _ in rows:
                    site = draft.sites[int(site_index)]
                    indices = torch.as_tensor(site.atoms, device=h.device, dtype=torch.long)
                    atoms = h[indices]
                    outgoing = pair[indices, metal]
                    incoming = pair[metal, indices]
                    occupancy = float(adjacency[list(site.atoms), metal].mean())
                    meta = h.new_tensor([len(site.atoms) / 8, len(site.x_atoms) / 4, occupancy])
                    features.append(
                        torch.cat(
                            (
                                atoms.mean(0),
                                atoms.amax(0),
                                h[metal],
                                outgoing.mean(0),
                                incoming.mean(0),
                                outgoing.amax(0),
                                incoming.amax(0),
                                meta,
                            )
                        )
                    )
                if features:
                    site_logits = self.site_head(torch.stack(features)).float()
                    verbs = torch.as_tensor(rows[:, 1], device=h.device, dtype=torch.long)
                    scores.append(site_logits.gather(1, verbs[:, None]).squeeze(1))
                continue
            for start in range(0, len(rows), self.action_chunk_size):
                ids = torch.as_tensor(
                    rows[start : start + self.action_chunk_size, 1:], device=h.device, dtype=torch.long
                )

                def score(nodes, pairs, indices, kind=kind_id):
                    verbs, i, j, a = indices.T
                    if kind == 0:
                        f = torch.cat((pairs[i, j] + pairs[j, i], torch.abs(pairs[i, j] - pairs[j, i])), -1)
                        logits = self.ordinary_head(f)
                    else:
                        emb = self.action_kind.weight[kind].expand(len(i), -1)
                        f = torch.cat(
                            (
                                nodes[i] + nodes[j],
                                nodes[a],
                                (pairs[i, j] + pairs[j, i]) / 2,
                                pairs[i, a] + pairs[j, a],
                                pairs[a, i] + pairs[a, j],
                                torch.abs(pairs[i, a] - pairs[j, a]),
                                torch.abs(pairs[a, i] - pairs[a, j]),
                                emb,
                            ),
                            -1,
                        )
                        logits = self.unit_head(f)
                    return logits.float().gather(1, verbs[:, None]).squeeze(1)

                if (
                    self.checkpoint_action_head
                    and len(actions) > self.action_checkpoint_threshold
                    and torch.is_grad_enabled()
                ):
                    selected = checkpoint(score, h, pair, ids, use_reentrant=False)
                else:
                    selected = score(h, pair, ids)
                scores.append(selected)
        logits = torch.cat(scores).float()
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
        )

    def forward(self, draft):
        return self.distribution(draft)
