"""Reactant-conditioned discrete flow over complete six-slot edit sequences."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from AlphaTMC.model.blocks import DirectedTriangle
from AlphaTMC.model.primitives import _time_embedding
from AlphaTMC.model.runtime.coordination_discrete_flow import sample_mask_path
from .connectivity_velocity import ReactantChemistryEncoder
from .runtime.edit_sequence_tokens import MASK, PAD, SLOTS, STOP


@dataclass
class EditMemory:
    atoms: torch.Tensor
    atom_mask: torch.Tensor
    sites: torch.Tensor
    site_mask: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor


def mask_actions(target, time, *, generator=None):
    """Hide the operation and its entire site together with probability 1-t."""
    op = target[..., 0]
    current = sample_mask_path(op, torch.ones_like(op, dtype=torch.bool), time, MASK, generator=generator)
    sites = target[..., 1:].masked_fill((current == MASK)[..., None], -1)
    return torch.cat((current[..., None], sites), dim=-1)


def _pair_index(tokens, n):
    i, j = tokens[..., 1:].unbind(-1)
    return (i * (2 * n - i - 1) // 2 + j - i - 1).clamp_min(0)


class EditSequenceFlow(nn.Module):
    """Posterior over the clean edit at each slot, given R and revealed edits."""

    def __init__(
        self, config=None, width=128, heads=4, layers=2, *, packed_triangles=True, causal_prefix=False
    ):
        super().__init__()
        self.reactant_encoder = ReactantChemistryEncoder(config)
        for block in self.reactant_encoder.modules():
            if isinstance(block, DirectedTriangle):
                block.packed_projections = packed_triangles
        enc = self.reactant_encoder.config
        self.atom_projection = nn.Linear(enc.node_dim, width)
        self.pair_projection = nn.Linear(enc.pair_dim, width)
        self.site_norm = nn.LayerNorm(width)
        self.operation = nn.Embedding(MASK + 1, width)
        self.position = nn.Embedding(SLOTS, width)
        self.causal_prefix = causal_prefix
        self.time = (
            None
            if causal_prefix
            else nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        )
        self.blocks = nn.ModuleList(
            nn.TransformerDecoderLayer(
                width, heads, 4 * width, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.output_norm = nn.LayerNorm(width)
        self.operation_head = nn.Linear(width, PAD + 1)
        self.site_query = nn.Linear(width, STOP * width)
        # Rows enumerate possible edit counts, columns are edit slots.
        slot = torch.arange(SLOTS)[None]
        length = torch.arange(1, SLOTS + 1)[:, None]
        grammar = torch.where(slot < length, 0, torch.where(slot == length, 1, 2))
        self.register_buffer("grammar", grammar, persistent=False)
        self.register_buffer("future_slots", slot > slot.T, persistent=False)

    def load_reactant_weights(self, actor_state_dict):
        """Warm-start the entire shared encoder from an EditTMC actor state dict."""
        keys = self.reactant_encoder.state_dict()
        self.reactant_encoder.load_state_dict({key: actor_state_dict[key] for key in keys})

    def condition(self, inputs):
        encoded = self.reactant_encoder(inputs)
        return self.build_edit_memory(inputs, self.atom_projection(encoded.node), encoded.pair)

    def build_edit_memory(self, inputs, atoms, pair_features):
        mask = inputs["atom_mask"]
        n = mask.size(1)
        if n < 2:
            raise ValueError("An edit requires at least two atoms")
        i, j = torch.triu_indices(n, n, offset=1, device=mask.device)
        pair = (pair_features[:, i, j] + pair_features[:, j, i]) * 0.5
        sites = self.site_norm(self.pair_projection(pair) + atoms[:, i] + atoms[:, j])
        valid = mask[:, i] & mask[:, j]
        metal = inputs["metal_index"][:, None]
        donors = valid & (i != metal) & (j != metal)
        hydrogen = (inputs["elements"][:, i] == 1) | (inputs["elements"][:, j] == 1)
        site_mask = torch.stack((valid, donors & ~hydrogen, donors & hydrogen), dim=1)
        return EditMemory(atoms, mask, sites, site_mask.repeat_interleave(2, dim=1), i, j)

    def _allow_operations(self, op, memory):
        category = torch.where(op < STOP, 0, op - STOP + 1)
        compatible = ((op[:, None] == MASK) | (self.grammar == category[:, None])).all(-1)
        allowed = torch.stack(
            [(compatible[..., None] & (self.grammar == c)).any(1) for c in range(3)], dim=-1
        )
        edit = allowed[..., :1] & memory.site_mask.any(-1)[:, None]
        return torch.cat((edit, allowed[..., 1:]), dim=-1)

    def decode(self, memory, current, time, *, graph_context=None):
        if self.causal_prefix:
            # Predict slot j from BOS and actions strictly before j. Reuse MASK as BOS.
            bos = current.new_full((current.size(0), 1, 3), -1)
            bos[..., 0] = MASK
            current = torch.cat((bos, current[:, :-1]), dim=1)
        op = current[..., 0]
        batch = torch.arange(op.size(0), device=op.device)[:, None]
        site = memory.sites[batch, _pair_index(current, memory.atoms.size(1))]
        sequence = self.operation(op) + self.position.weight + site * (op < STOP)[..., None]
        if graph_context is not None:
            sequence = sequence + graph_context
        if self.time is not None:
            time_features = _time_embedding(time, sequence.size(-1)).to(sequence.dtype)
            sequence = sequence + self.time(time_features)[:, None]
        for block in self.blocks:
            sequence = block(
                sequence,
                memory.atoms,
                memory_key_padding_mask=~memory.atom_mask,
                tgt_mask=self.future_slots if self.causal_prefix else None,
            )
        hidden = self.output_norm(sequence)
        logits = self.operation_head(hidden).float()
        if self.causal_prefix:
            finished = (op == STOP) | (op == PAD)
            can_edit = ~finished[..., None] & memory.site_mask.any(-1)[:, None]
            can_stop = ~finished & (op < STOP)
            allowed = torch.cat((can_edit, can_stop[..., None], finished[..., None]), dim=-1)
            return hidden, logits.masked_fill(~allowed, -torch.inf)
        return hidden, logits.masked_fill(~self._allow_operations(op, memory), -torch.inf)

    def site_logits(self, memory, hidden, opcode):
        """Return conditional site logits [batch, slots, unordered atom pairs].

        Control slots have no physical site. Their placeholder query is excluded
        from the loss and from sampling.
        """
        batch, slots, width = hidden.shape
        kind = opcode.clamp_max(STOP - 1)
        queries = self.site_query(hidden).reshape(batch, slots, STOP, width)
        index = kind[..., None, None].expand(-1, -1, 1, width)
        query = queries.gather(2, index).squeeze(2)
        scores = torch.bmm(query, memory.sites.transpose(1, 2)).float() * width**-0.5
        valid = memory.site_mask[torch.arange(batch, device=hidden.device)[:, None], kind]
        return scores.masked_fill(~valid, -torch.inf)

    def forward(self, inputs, current, time):
        memory = self.condition(inputs)
        hidden, logits = self.decode(memory, current, time)
        return memory, hidden, logits

    def loss(self, inputs, target, *, time=None, generator=None):
        """Joint operation/site cross entropy on masked slots, averaged over B x 6."""
        if target.ndim != 3 or target.shape[1:] != (SLOTS, 3):
            raise ValueError("Expected [batch, 6, 3] packed trajectories")
        if self.causal_prefix:
            current = target
            active = target[..., 0] != PAD
        else:
            if time is None:
                time = torch.rand(target.size(0), device=target.device, generator=generator)
            current = mask_actions(target, time, generator=generator)
            active = current[..., 0] == MASK
        memory, hidden, logits = self(inputs, current, time)
        op = target[..., 0]
        loss = F.cross_entropy(logits[active], op[active], reduction="sum")
        edited = active & (op < STOP)
        site = self.site_logits(memory, hidden, op)[edited]
        labels = _pair_index(target[edited], memory.atoms.size(1))
        return (loss + F.cross_entropy(site, labels, reduction="sum")) / op.numel()

    @torch.no_grad()
    def sample(self, inputs, *, generator=None, decoding="sample"):
        """Reveal six slots with native sampling, greedy actions, or fixed-order greedy decoding."""
        if decoding not in ("sample", "greedy-random-order", "greedy-left-to-right"):
            raise ValueError(f"Unknown decoding mode: {decoding}")
        if self.causal_prefix and decoding != "greedy-left-to-right":
            raise ValueError("Causal prefix evaluation requires greedy-left-to-right decoding")
        memory = self.condition(inputs)
        batch = torch.arange(memory.atoms.size(0), device=memory.atoms.device)
        current = batch.new_full((len(batch), SLOTS, 3), -1)
        current[..., 0] = MASK
        if decoding == "greedy-left-to-right":
            order = torch.arange(SLOTS, device=batch.device).expand(len(batch), -1)
            # Expected ordered reveal times of SLOTS independent uniform clocks.
            times = (order + 1) / (SLOTS + 1)
        else:
            clocks = torch.rand(current.shape[:2], device=batch.device, generator=generator)
            times, order = clocks.sort(dim=1)
        for step in range(SLOTS):
            slot = order[:, step]
            hidden, logits = self.decode(memory, current, times[:, step])
            op_scores = logits[batch, slot]
            if decoding == "sample":
                op = torch.multinomial(op_scores.softmax(-1), 1, generator=generator)[:, 0]
            else:
                op = op_scores.argmax(-1)
            current[batch, slot, 0] = op
            edits = op < STOP
            rows, positions = batch[edits], slot[edits]
            if rows.numel():
                site = self.site_logits(memory, hidden[batch, slot][:, None], op[:, None])[edits, 0]
                if decoding == "sample":
                    choice = torch.multinomial(site.softmax(-1), 1, generator=generator)[:, 0]
                else:
                    choice = site.argmax(-1)
                current[rows, positions, 1] = memory.first[choice]
                current[rows, positions, 2] = memory.second[choice]
        return current
