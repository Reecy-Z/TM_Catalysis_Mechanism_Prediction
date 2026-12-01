"""A/B/C with direct structured basic-action probabilities and a total rate.

No top-k joint proposals, reaction templates, coordinates, or independent D edits.
Pair actions: p(type) p(atom pair | type).
Bond-donor actions: p(type) p(donor bond | type) p(acceptor | donor bond,type).
"""

from dataclasses import replace
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .conservative_graph_flow import ConservativeGraphFlow, ConservativeGraphConfig
from .tmc_be_hierarchical_flow import _pair_mask


def masked_logsoftmax(scores, mask, dim):
    if scores.shape[dim] == 0:
        return scores.float()
    any_valid = mask.any(dim=dim, keepdim=True)
    safe = torch.where(
        any_valid,
        scores.float().masked_fill(~mask, -torch.inf),
        torch.zeros_like(scores, dtype=torch.float32),
    )
    return F.log_softmax(safe, dim=dim).masked_fill(~mask, -torch.inf)


def event_log_probability(distribution, label):
    typ, i, j = map(int, label)
    result = distribution["type_logp"][typ]
    if typ < 9:
        return result + distribution["pair_logp"][i, j, typ]
    u = typ - 9
    return result + distribution["resource_logp"][i, u] + distribution["acceptor_logp"][i, j, u]


def distribution_mode(distribution):
    scores = []
    labels = []
    for typ in range(13):
        if not bool(distribution["type_mask"][typ]):
            continue
        if typ < 9:
            local = distribution["pair_logp"][..., typ]
        else:
            u = typ - 9
            local = distribution["resource_logp"][:, u, None] + distribution["acceptor_logp"][..., u]
        flat = int(local.reshape(-1).argmax())
        i, j = divmod(flat, local.shape[1])
        labels.append((typ, i, j))
        scores.append(local[i, j] + distribution["type_logp"][typ])
    return labels[int(torch.stack(scores).argmax())] if scores else (-1, -1, -1)


def sample_label(distribution, rng):
    def choose(logp):
        p = logp.detach().float().exp().cpu().numpy().astype(np.float64).reshape(-1)
        if not np.isfinite(p).all() or p.sum() <= 0:
            raise ValueError("No valid probability mass")
        return int(rng.choice(len(p), p=p / p.sum()))

    typ = choose(distribution["type_logp"])
    if typ < 9:
        local = distribution["pair_logp"][..., typ]
        flat = choose(local)
        i, j = divmod(flat, local.shape[1])
    else:
        u = typ - 9
        i = choose(distribution["resource_logp"][:, u])
        j = choose(distribution["acceptor_logp"][i, :, u])
    return typ, i, j


class BasicUnitJumpFlow(ConservativeGraphFlow):
    architecture_version = "basic_complete_unit_direct_factorized_jump_a3_b3_c6_v1"

    def __init__(self, config=None):
        super().__init__(config or ConservativeGraphConfig())
        del self.edit_head
        d, p = self.config.node_dim, self.config.pair_dim
        self.unit_node_encoder = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        self.unit_pair_encoder = nn.Sequential(nn.Linear(3, p), nn.SiLU(), nn.Linear(p, p))
        self.basic_pair_head = nn.Sequential(
            nn.LayerNorm(2 * d + 2 * p), nn.Linear(2 * d + 2 * p, d), nn.SiLU(), nn.Linear(d, 9)
        )
        self.type_head = nn.Sequential(nn.LayerNorm(d + p), nn.Linear(d + p, d), nn.SiLU(), nn.Linear(d, 13))
        self.resource_head = nn.Sequential(
            nn.LayerNorm(d + p), nn.Linear(d + p, d), nn.SiLU(), nn.Linear(d, 4)
        )
        self.donor_query = nn.Linear(d + p, 4 * 32)
        self.acceptor_key = nn.Linear(d, 4 * 32)
        self.acceptor_pair_bias = nn.Linear(p, 4)
        self.occupancy_bias = nn.Linear(1, 4, bias=False)

    def features_for_actions(self, cache, current, time, *, topology):
        domains = current["unit_domains"]
        mask = cache.atom_mask
        valid = _pair_mask(mask)
        b, n = mask.shape
        atom_resources = torch.zeros((b, n, 2), device=mask.device)
        pair_resources = torch.zeros((b, n, n, 3), device=mask.device)
        for row, domain in enumerate(domains):
            k = domain["pair_mask"].shape[0]
            atom_resources[row, :k] = domain["atom_resources"].float() / 8
            pair_resources[row, :k, :k] = domain["pair_resources"].float() / 4
        dynamic_cache = replace(
            cache,
            node=cache.node + self.unit_node_encoder(atom_resources) * mask[..., None],
            pair=cache.pair + self.unit_pair_encoder(pair_resources) * valid[..., None],
        )
        return self.dynamic_features(dynamic_cache, current, time, topology=topology)

    def forward_with_conditioning(self, cache, current, time, *, topology, return_aux=False):
        domains = current["unit_domains"]
        mask = cache.atom_mask
        valid = _pair_mask(mask)
        b, n = mask.shape
        h, pair = self.features_for_actions(cache, current, time, topology=topology)
        logits = self.basic_pair_head(
            torch.cat(
                (
                    h[:, :, None].expand(-1, -1, n, -1),
                    h[:, None].expand(-1, n, -1, -1),
                    pair,
                    pair.transpose(1, 2),
                ),
                -1,
            )
        ).float()
        # Homolytic actions are unordered. Heterolytic/transfer actions use the
        # first atom's physical role, never an arbitrary low/high atom label.
        logits = torch.stack(
            [
                0.5 * (logits[..., k] + logits.transpose(1, 2)[..., k]) if k in (0, 2) else logits[..., k]
                for k in range(9)
            ],
            -1,
        )
        pooled = torch.cat(
            (
                (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1),
                (pair * valid[..., None]).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)[:, None],
            ),
            -1,
        )
        types = self.type_head(pooled).float()
        rates = F.softplus(self.rate_head(pooled).float().squeeze(-1))
        distributions = []
        has_actions = []
        anchors = []
        for row, domain in enumerate(domains):
            pm, um = domain["pair_mask"], domain["unit_mask"]
            k = pm.shape[0]
            bonds = domain["bonds"]
            i, j = bonds.unbind(-1)
            hp = h[row, :k]
            pp = pair[row, :k, :k]
            resource = torch.cat((hp[i] + hp[j], 0.5 * (pp[i, j] + pp[j, i])), -1)
            rs = self.resource_head(resource).float()
            query = self.donor_query(resource).reshape(-1, 4, 32)
            key = self.acceptor_key(hp).reshape(k, 4, 32)
            # Q/K and learned layers follow caller autocast; normalization and
            # reductions use FP32, matching the existing precision policy.
            query = F.normalize(query.float(), dim=-1).to(key.dtype)
            key = F.normalize(key.float(), dim=-1).to(key.dtype)
            acc = torch.einsum("ehd,nhd->enh", query, key).float() * math.sqrt(32)
            acc = (
                acc
                + self.acceptor_pair_bias(pp[i] + pp[j]).float()
                + self.occupancy_bias(domain["unit_occupancy"].float()[..., None] / 4).float()
            )
            tm = torch.cat((pm.any((0, 1)), um.any((0, 1))))
            pl = masked_logsoftmax(logits[row, :k, :k].reshape(-1, 9), pm.reshape(-1, 9), 0).reshape(k, k, 9)
            rl = masked_logsoftmax(rs, um.any(1), 0)
            al = masked_logsoftmax(acc, um, 1)
            distributions.append(
                dict(
                    type_logp=masked_logsoftmax(types[row], tm, 0),
                    pair_logp=pl,
                    resource_logp=rl,
                    acceptor_logp=al,
                    type_mask=tm,
                    bonds=bonds,
                )
            )
            has_actions.append(tm.any())
            anchors.append((rs.sum() + acc.sum()) * 0.0)
        # Entire-terminal batches train only the rate; keep zero gradients
        # (rather than missing gradients) for mark heads under DDP.
        total_rate = (
            rates * torch.stack(has_actions)
            + torch.stack(anchors)
            + 0.0 * (logits.sum((1, 2, 3)) + types.sum(1))
        )
        out = dict(total_rate=total_rate, distributions=distributions)
        if return_aux:
            out.update(node=h, pair=pair, current_ring_membership=topology["atom_in_ring"])
        return out
