"""Static preparation, bounded-memory batches and objective wrapper for GeoDiff.

No chemical feature, loss weight, diffusion path or network width is changed.
"""

from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import zlib

import lmdb
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from baseline.GeoDiff.model.data import GeoDiffCondition, read_splits, collate_geodiff

_CACHE_ENVS = {}


def source_identity(path):
    path = Path(path).resolve()
    data = path / "data.mdb" if path.is_dir() else path
    stat = data.stat()
    _, split_hash = read_splits(path)
    return dict(
        path=str(path),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        split_sha256=split_hash,
        adapter_sha256=hashlib.sha256((Path(__file__).parent / "data.py").read_bytes()).hexdigest(),
    )


def encode_row(row):
    compact = {
        k: (
            v.numpy().astype(np.float32 if k == "target_coordinates" else np.uint8)
            if isinstance(v, torch.Tensor)
            else v
        )
        for k, v in row.items()
    }
    return zlib.compress(pickle.dumps(compact, protocol=5), 1)


def decode_row(raw):
    row = pickle.loads(zlib.decompress(raw))
    return {
        k: torch.from_numpy(v.astype(np.float32 if k == "target_coordinates" else np.int64))
        if isinstance(v, np.ndarray)
        else v
        for k, v in row.items()
    }


class PreparedGeoDiffDataset(Dataset):
    def __init__(self, cache, split="train"):
        self.cache = str(Path(cache).resolve())
        self.manifest = json.loads((Path(cache) / "manifest.json").read_text())
        if not self.manifest["complete"]:
            raise ValueError("Incomplete static cache")
        current = source_identity(self.manifest["source"]["path"])
        if current != self.manifest["source"]:
            raise ValueError("Source data, adapter or split changed; rebuild cache")
        groups, self.split_sha256 = read_splits(self.manifest["source"]["path"])
        self.keys = groups[split]
        self.split = split

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = (os.getpid(), self.cache)
        if key not in _CACHE_ENVS:
            _CACHE_ENVS[key] = lmdb.open(
                str(Path(self.cache) / "data.lmdb"), readonly=True, lock=False, readahead=False, subdir=False
            )
        with _CACHE_ENVS[key].begin() as t:
            raw = t.get(self.keys[index].encode())
        if raw is None:
            raise KeyError(self.keys[index])
        row = decode_row(raw)
        if row["id"] != self.keys[index]:
            raise ValueError("Cache ID mismatch")
        return row


def pin_condition(c):
    return GeoDiffCondition(
        **{
            f.name: getattr(c, f.name).pin_memory()
            if isinstance(getattr(c, f.name), torch.Tensor)
            else getattr(c, f.name)
            for f in fields(c)
        }
    )


def move_condition(c, device, non_blocking=True):
    return GeoDiffCondition(
        **{
            f.name: getattr(c, f.name).to(device, non_blocking=non_blocking)
            if isinstance(getattr(c, f.name), torch.Tensor)
            else getattr(c, f.name)
            for f in fields(c)
        }
    )


class GeoDiffObjective(nn.Module):
    """Make the whole loss a DDP forward. All-reduce uses atom-count weighting."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        # nn.Embedding(max_norm) mutates only rank-local selected rows. Project
        # all element rows identically instead, before each forward, to prevent
        # different DDP ranks from silently diverging in parameter values.
        self.core.global_nodes.element.max_norm = None

    def forward(self, condition, target, timesteps=None, noise=None):
        with torch.no_grad():
            w = self.core.global_nodes.element.weight
            torch.embedding_renorm_(w, torch.arange(len(w), device=w.device), 10.0, 2.0)
        return self.core.loss(condition, target, timesteps=timesteps, noise=noise)


def epoch_global_batches(size, global_batch, epoch, seed, sample_limit=None):
    """Shuffle full epochs; final partial epoch matches the requested exposure."""
    order = list(range(size))
    random.Random(seed + epoch).shuffle(order)
    if sample_limit is not None:
        order = order[:sample_limit]
    return [order[k : k + global_batch] for k in range(0, len(order), global_batch)]


def rank_partition(indices, sizes, world):
    """Balance sum(N*(N-1)) without changing global batch membership."""
    parts, costs = [[] for _ in range(world)], [0] * world
    capacity = (len(indices) + world - 1) // world
    for i in sorted(indices, key=lambda i: sizes[i], reverse=True):
        available = [r for r in range(world) if len(parts[r]) < capacity]
        rank = min(available, key=lambda r: (costs[r], len(parts[r]), r))
        parts[rank].append(i)
        costs[rank] += sizes[i] * (sizes[i] - 1)
    return parts


def microbatches(indices, sizes, cap, pair_budget):
    chunks, current, cost = [], [], 0
    for i in indices:
        n = sizes[i]
        q = n * (n - 1)
        if q > pair_budget:
            raise ValueError("Pair budget cannot hold largest molecule")
        if current and (len(current) >= cap or cost + q > pair_budget):
            chunks.append(current)
            current, cost = [], 0
        current.append(i)
        cost += q
    if current:
        chunks.append(current)
    return chunks


def make_adam(params, lr=3e-4, fused=True):
    return torch.optim.Adam(params, lr=lr, betas=(0.95, 0.999), weight_decay=0.0, fused=fused)
