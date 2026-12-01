"""Cache per-reactant chemistry once; draw one verified order per pair at collation."""

import hashlib
import json
from pathlib import Path
import pickle
import zlib

import numpy as np
import torch

from .edit_sequence_tokens import SLOTS, pack_actions, pack_reactants


def prepare_edit_record(ident, source, group):
    inputs = pack_reactants([source])
    inputs.pop("source_topology")  # Its size depends on the other members of the batch.
    edits = group["edits"]
    actions = list(edits)
    if len(edits) < SLOTS:
        actions.append(dict(verb="STOP", kind="global", atoms=[]))
    tokens = pack_actions(actions, int(inputs["metal_index"][0]), source.n_atoms)
    expected = list("012345"[: len(edits)])
    if not group["orders"] or any(sorted(s) != expected for s in group["orders"]):
        raise ValueError(f"Invalid verified permutations for {ident}")
    return dict(
        id=ident,
        n=source.n_atoms,
        inputs={k: v[0].numpy() for k, v in inputs.items()},
        tokens=tokens.numpy(),
        orders=group["orders"],
    )


def pack_cached_batch(rows, rng, device):
    """Pad immutable source inputs, then uniformly sample an order for each pair."""
    n = max(r["n"] for r in rows)
    inputs = {}
    for key, example in rows[0]["inputs"].items():
        shape = (len(rows),) + (n,) * example.ndim
        values = np.full(shape, -1 if key == "atom_to_super" else 0, dtype=example.dtype)
        for i, row in enumerate(rows):
            values[(i,) + (slice(0, row["n"]),) * example.ndim] = row["inputs"][key]
        inputs[key] = torch.from_numpy(values).to(device, non_blocking=True)

    target = np.stack([r["tokens"] for r in rows])
    graphs = []
    for i, row in enumerate(rows):
        order = rng.choice(row["orders"])
        target[i, : len(order)] = row["tokens"][[int(s) for s in order]]
        if "ac" in row:
            ac = row["ac"]
            for step in range(min(len(order) + 1, SLOTS)):
                graphs.append((i, step, ac["graphs"][ac["prefixes"][order[:step]]]))
    if graphs:
        from .causal_edit_graph import pack_snapshots

        inputs["prefix_graphs"] = pack_snapshots(graphs, n, device)
    return inputs, torch.from_numpy(target).to(device, non_blocking=True)


def load_edit_training_cache(directory):
    """Load cached CPU examples, verifying every shard against its manifest."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["split"] != "train":
        raise ValueError("Expected a training cache")
    rows = []
    for shard in manifest["shards"]:
        payload = (directory / shard["file"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != shard["sha256"]:
            raise ValueError(f"Corrupt edit cache shard: {shard['file']}")
        records = pickle.loads(zlib.decompress(payload))
        if len(records) != shard["pairs"]:
            raise ValueError("Invalid edit cache shard length")
        rows.extend(records)
    if len(rows) != manifest["pairs"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete or duplicated cached training set")
    return rows
