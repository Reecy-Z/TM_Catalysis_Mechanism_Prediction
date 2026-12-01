"""PyTorch port of rexgen_direct local WL, sigmoid pair attention, and WL-difference ranking."""

import numpy as np
import torch
from torch import nn
from .data import invert, dense


def atom_features(r, rank):
    z, deg, val, arom, q = r["atom"].T
    pieces = [
        np.eye(119, dtype="f")[z],
        np.eye(6, dtype="f")[deg.clip(0, 5)],
        np.eye(6, dtype="f")[(val - 1).clip(0, 5)],
        np.eye(6, dtype="f")[np.zeros_like(z)],
        arom[:, None],
    ]
    if rank:
        pieces.append(np.eye(7, dtype="f")[(q + 3).clip(0, 6)])
    return np.concatenate(pieces, 1).astype("f")


def initialize(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=min(0.1, m.in_features**-0.5))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


def edge_table(vocab):
    # Table lookup is equivalent to a linear map on bond type/coordination,
    # conjugation, and ring membership; four flag combinations per type.
    v = vocab + [-1]
    return torch.tensor(
        [
            [*(float(i == k) for k in range(len(v))), float(flags & 1), float(flags >> 1)]
            for i in range(len(v))
            for flags in range(4)
        ]
    )


def attach(r, vocab, lut):
    n = len(r["z"])
    a = dense(n, r["source"])
    i, j = r["source"][:, :2].T
    flags = np.zeros_like(a)
    flags[i, j] = flags[j, i] = r["ring"] + 2 * r["conj"].astype("i2")
    r["edge_code"] = lut[a] * 4 + flags
    r["idx_t"] = lut[dense(n, r["target"])]
    r["center_x"] = atom_features(r, False)
    r["rank_x"] = atom_features(r, True)
    r["source_code"] = a
    return r


def arrays(a, device, dtype=None):
    return torch.as_tensor(a, device=device, dtype=dtype)


class LocalWL(nn.Module):
    def __init__(self, dim, h, vocab, pool):
        super().__init__()
        self.register_buffer("basis", edge_table(vocab))
        b = self.basis.size(1)
        self.input = nn.Linear(dim, h, bias=False)
        self.nei = nn.Linear(h, h, bias=False)
        self.bond = nn.Linear(b, h)
        self.join = nn.Linear(2 * h, h)
        self.pool = pool
        if pool:
            self.na = nn.Linear(h, h, bias=False)
            self.nb = nn.Linear(b, h, bias=False)
            self.sa = nn.Linear(h, h, bias=False)

    def forward(self, x, ij, types):
        h = self.input(x).relu()
        src, dst = ij
        b = self.bond(self.basis)[types]
        for layer in range(3):
            if layer == 2 and self.pool:
                m = self.na(h)[src] * self.nb(self.basis)[types]
                return torch.zeros_like(h).index_add_(0, dst, m) * self.sa(h)
            m = (self.nei(h)[src] + b).relu()
            h = self.join(torch.cat((h, torch.zeros_like(h).index_add_(0, dst, m)), 1)).relu()
        return h


class Center(nn.Module):
    def __init__(self, dim, vocab, h=300):
        super().__init__()
        self.wl = LocalWL(dim, h, vocab, True)
        self.att = nn.Linear(h, h, bias=False)
        self.base = nn.Linear(h, h, bias=False)
        self.context = nn.Linear(h, h)
        self.attout = nn.Linear(h, 1)
        self.out = nn.Linear(h, len(vocab))
        # Pair basis = directed edge code, no-edge indicator and component indicators.
        e = self.wl.basis
        table = []
        for status in range(4):
            table.append(
                torch.cat(
                    (
                        e,
                        torch.tensor(
                            [
                                [(i // 4 == 0), status == 2, status != 2, status == 0, status != 0]
                                for i in range(len(e))
                            ]
                        ).float(),
                    ),
                    1,
                )
            )
        self.register_buffer("pair_basis", torch.cat(table))
        self.att_pair = nn.Linear(self.pair_basis.size(1), h)
        self.pair = nn.Linear(self.pair_basis.size(1), h, bias=False)
        self.register_buffer("reverse", torch.tensor([vocab.index(invert(v)) for v in vocab]))
        self.orient = nn.Linear(h, len(vocab), bias=False)
        self.register_buffer("directed", self.reverse.ne(torch.arange(len(vocab))))
        self.apply(initialize)

    def forward(self, g):
        x, ij, ty, positions, codes, mask = g
        hidden = self.wl(x, ij, ty)
        n, m = codes.shape[:2]
        h = hidden.new_zeros((n * m, hidden.size(1))).index_copy_(0, positions, hidden).view(n, m, -1)

        def pair_sum(t):
            return t[:, :, None, :] + t[:, None, :, :]

        att = (
            self.attout((pair_sum(self.att(h)) + self.att_pair(self.pair_basis)[codes]).relu())
            .squeeze(-1)
            .sigmoid()
        )
        ctx = torch.bmm(att * mask[:, None, :], h)
        logits = self.out(
            (pair_sum(self.base(h) + self.context(ctx)) + self.pair(self.pair_basis)[codes]).relu()
        )
        # Only directed donation classes require distinguishing donor from acceptor.
        ori = self.orient(h) * self.directed
        logits = logits + ori[:, :, None, :] - ori[:, None, :, :]
        return 0.5 * (logits + logits.transpose(1, 2)[..., self.reverse])


def pack_center(rows, device, vocab, with_targets=True):
    m = max(len(r["z"]) for r in rows)
    b = len(rows)
    nclass = len(vocab)
    stride = (nclass + 1) * 4
    codes = np.zeros((b, m, m), np.int32)
    targ = np.zeros_like(codes)
    mask = np.zeros((b, m), bool)
    edges = []
    types = []
    positions = []
    offset = 0
    for k, r in enumerate(rows):
        n = len(r["z"])
        e = r["edge_code"]
        i, j = (r["source_code"] > 0).nonzero()
        comp = r["component"]
        status = np.where(comp[:, None] == comp[None, :], 1, 2) if comp.max() else 0
        codes[k, :n, :n] = e + status * stride
        mask[k, :n] = True
        if with_targets:
            targ[k, :n, :n] = r["idx_t"]
        edges.append(np.stack((i, j)) + offset)
        types.append(e[i, j])
        offset += n
        positions.append(k * m + np.arange(n))
    g = (
        arrays(np.concatenate([r["center_x"] for r in rows]), device),
        arrays(np.concatenate(edges, 1), device, torch.long),
        arrays(np.concatenate(types), device, torch.long),
        arrays(np.concatenate(positions), device),
        arrays(codes, device, torch.long),
        arrays(mask, device),
    )
    return g, arrays(targ, device, torch.long) if with_targets else None


class Ranker(nn.Module):
    def __init__(self, dim, vocab, h=500):
        super().__init__()
        self.wl = LocalWL(dim, h, vocab, False)
        self.nei = nn.Linear(h, h, bias=False)
        self.bond = nn.Linear(self.wl.basis.size(1), h)
        self.join = nn.Linear(2 * h, h)
        self.hidden = nn.Linear(h, h)
        self.out = nn.Linear(h, 1)
        self.apply(initialize)

    def forward(self, x, ij, ty, ref, group, count, bias):
        h = self.wl(x, ij, ty)
        diff = h - h[ref]
        src, dst = ij
        m = (self.nei(diff)[src] + self.bond(self.wl.basis)[ty]).relu()
        d = self.join(torch.cat((diff, torch.zeros_like(diff).index_add_(0, dst, m)), 1)).relu()
        pooled = d.new_zeros(count, d.size(1)).index_add_(0, group, d)
        return self.out(self.hidden(pooled).relu()).flatten().float() + bias
