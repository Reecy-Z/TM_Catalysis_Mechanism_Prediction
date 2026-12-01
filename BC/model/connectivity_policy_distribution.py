"""Hierarchical STOP/type -> location policy over the current masked domain."""

import math
import numpy as np
import torch
from torch.distributions import Categorical

from .connectivity_rl_state import KINDS
from AlphaTMC.model.runtime.constants import TM_SET

TYPE_NAMES = ("STOP",) + tuple(f"{verb}_{kind}" for kind in KINDS for verb in ("ADD", "REMOVE"))


def metal_action_mask(table, symbols):
    """Any actual participant, including either donor or the acceptor; never STOP."""
    participants = table[:, 2:5].copy()
    # Ring column 2 is a registry index, not a participant atom. The metal is
    # explicitly in column 3; all ring-site actions are metal-related.
    participants[table[:, 0] == KINDS.index("ring_pi"), 0] = -1
    if np.any(participants >= len(symbols)):
        raise ValueError("Action atom index out of bounds")
    flags = np.array([s in TM_SET for s in symbols], dtype=bool)
    return ((participants >= 0) & flags[np.maximum(participants, 0)]).any(1) & (table[:, 0] >= 0)


class HierarchicalActionDistribution:
    """Single-state categorical interface, with explicit two-stage sampling.

    Joint log probability = log p(type) + log p(location | type). Empty
    structural types are masked; STOP has one site when the catalog allows it.
    The initial state has no STOP row, so its type probability is exactly zero.
    Optional metal_mask enforces 70/30 of NON-STOP probability, independent of
    candidate counts and learned scores. Type marginals are reweighted before
    sampling, then positions are sampled conditional on the selected type.
    STOP probability is unchanged by metal reweighting. Binding protection is
    applied by the draft catalogue before normalization; no valence solve here.
    """

    def __init__(self, type_logits, site_logits, table, *, metal_mask=None, metal_fraction=0.70, kinds=KINDS):
        self.type_names = ("STOP",) + tuple(f"{verb}_{kind}" for kind in kinds for verb in ("ADD", "REMOVE"))
        if type_logits.shape != (len(self.type_names),) or site_logits.ndim != 1:
            raise ValueError(
                f"One state with {len(self.type_names)} type logits and vector site logits required"
            )
        if len(table) != len(site_logits) or not len(table):
            raise ValueError("Nonempty legal action catalogue required; no fallback to forbidden STOP")
        if np.any(table[:, 1] > 1):
            raise ValueError("Unknown action verb: only ADD and REMOVE are supported")
        stop_rows = np.flatnonzero(table[:, 0] < 0)
        if len(stop_rows) > 1 or (len(stop_rows) and stop_rows[0] != 0):
            raise ValueError("When available, the single global STOP must be first")
        group = np.where(table[:, 0] < 0, 0, 1 + 2 * table[:, 0] + table[:, 1])
        self.indices = {}
        self.sites = {}
        self.site_subgroups = {}
        device = site_logits.device
        available = torch.as_tensor(np.bincount(group, minlength=len(self.type_names)) > 0, device=device)
        self.type_distribution = Categorical(logits=type_logits.float().masked_fill(~available, -torch.inf))
        self.requested_metal_fraction = metal_fraction if metal_mask is not None else None
        self.effective_metal_fraction = None
        self.metal_mask = None
        class_logtypes = {}
        class_weights = {}
        class_present = {}
        if metal_mask is not None:
            metal_mask = np.asarray(metal_mask, dtype=bool)
            if metal_mask.shape != (len(table),) or (len(stop_rows) and metal_mask[0]):
                raise ValueError("Invalid metal action mask")
            if not 0 < metal_fraction < 1:
                raise ValueError("Metal fraction must be strictly between zero and one")
            self.metal_mask = torch.as_tensor(metal_mask, device=device)
            for metal in (True, False):
                present = (
                    np.bincount(group[(group > 0) & (metal_mask == metal)], minlength=len(self.type_names))
                    > 0
                )
                if present.any():
                    class_present[metal] = present
                    class_logtypes[metal] = Categorical(
                        logits=type_logits.float().masked_fill(
                            ~torch.as_tensor(present, device=device), -torch.inf
                        )
                    ).logits
                    class_weights[metal] = metal_fraction if metal else 1 - metal_fraction
            if class_weights:
                normalizer = sum(class_weights.values())
                class_weights = {m: w / normalizer for m, w in class_weights.items()}
                self.effective_metal_fraction = class_weights.get(True, 0.0)
                # q(type|nonSTOP) = sum_class w_class q(type|class).
                # Do NOT sample a class first; use these type marginals directly.
                log_nonstop = torch.logsumexp(self.type_distribution.logits[1:], 0)
                marginal = [self.type_distribution.logits[0]]
                for g in range(1, len(self.type_names)):
                    parts = [
                        math.log(class_weights[m]) + lp[g]
                        for m, lp in class_logtypes.items()
                        if class_present[m][g]
                    ]
                    marginal.append(
                        log_nonstop + torch.logsumexp(torch.stack(parts), 0)
                        if parts
                        else type_logits.new_tensor(-torch.inf, dtype=torch.float32)
                    )
                self.type_distribution = Categorical(logits=torch.stack(marginal))
        joint = torch.zeros_like(site_logits, dtype=torch.float32)
        for g in np.unique(group):
            g = int(g)
            positions_np = np.flatnonzero(group == g)
            idx = torch.as_tensor(positions_np, device=device)
            if g and class_weights:
                # Bayes' rule gives class mass conditional on this already chosen
                # type. Separate site normalizations prevent candidate-count bias.
                parts = []
                subgroups = []
                local_metal = metal_mask[positions_np]
                for m, lp in class_logtypes.items():
                    local = np.flatnonzero(local_metal == m)
                    if not len(local):
                        continue
                    positions = torch.as_tensor(local, device=device)
                    sub = Categorical(logits=site_logits[idx[positions]].float())
                    parts.append(math.log(class_weights[m]) + lp[g])
                    subgroups.append((positions, sub))
                log_weights = torch.stack(parts).log_softmax(0)
                conditional_logits = torch.empty(len(idx), device=device, dtype=torch.float32)
                for lw, (positions, sub) in zip(log_weights, subgroups):
                    conditional_logits = conditional_logits.index_copy(0, positions, lw + sub.logits)
                conditional = Categorical(logits=conditional_logits)
                self.site_subgroups[g] = [
                    (lw.exp(), sub, len(positions)) for lw, (positions, sub) in zip(log_weights, subgroups)
                ]
            else:
                conditional = Categorical(logits=site_logits[idx].float())
            self.indices[g] = idx
            self.sites[g] = conditional
            joint = joint.index_copy(0, idx, self.type_distribution.logits[g] + conditional.logits)
        self.logits = joint

    @property
    def probs(self):
        return self.logits.exp()

    def log_prob(self, value):
        return self.logits[value.long()]

    def sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            sample_shape = torch.Size(sample_shape)
            groups = self.type_distribution.sample(sample_shape)
            if not sample_shape:
                g = int(groups)
                return self.indices[g][self.sites[g].sample()]
            flat = groups.reshape(-1)
            result = torch.empty_like(flat)
            for g, indices in self.indices.items():
                selected = torch.nonzero(flat == g).flatten()
                if len(selected):
                    result[selected] = indices[self.sites[g].sample((len(selected),))]
            return result.reshape(sample_shape)

    def entropy(self):
        """Exact joint Shannon entropy, for reporting and probability checks."""
        return self.type_distribution.entropy() + sum(
            self.type_distribution.probs[g] * s.entropy() for g, s in self.sites.items()
        )

    def exploration_entropy(self):
        """Type entropy + expected site entropy normalized by log(site count).

        Prevent the PPO entropy bonus from favoring a type solely because it
        has millions of addresses. The policy log-probability remains exact.
        Singleton (including STOP) site entropy is zero.
        """
        result = self.type_distribution.entropy()
        for g, s in self.sites.items():
            if g in self.site_subgroups:
                # No entropy bonus merely for having both metal/ligand sites.
                for weight, sub, n in self.site_subgroups[g]:
                    if n > 1:
                        result = result + self.type_distribution.probs[g] * weight * sub.entropy() / math.log(
                            n
                        )
                continue
            n = len(self.indices[g])
            if n > 1:
                result = result + self.type_distribution.probs[g] * s.entropy() / math.log(n)
        return result
