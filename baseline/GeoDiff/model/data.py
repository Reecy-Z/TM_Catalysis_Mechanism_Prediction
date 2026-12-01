"""Full, repaired TMC-BE -> explicit-H coordinates, using the existing 3D split.

The stored dataset is a *joint masked* dataset. This coordinate-only task
deliberately takes `targets.tmc_be` as its supplied chemical condition, NOT
`tmc_be` (which has metal coordination removed). No coordinates enter Condition.
"""

from dataclasses import dataclass, fields
from pathlib import Path
import csv
import hashlib
import os
import pickle

import lmdb
import numpy as np
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from AlphaTMC.model.runtime.xyz_io import read_xyz

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = Path(os.environ.get("TMC_GEOMETRY_DB", ROOT / "data/geometry/data.lmdb"))
_ENVS = {}


def read_record(path, key):
    path = str(Path(path).resolve())
    cache = (os.getpid(), path)
    if cache not in _ENVS:
        _ENVS[cache] = lmdb.open(path, readonly=True, lock=False, readahead=False, subdir=Path(path).is_dir())
    with _ENVS[cache].begin() as txn:
        raw = txn.get(key.encode() if isinstance(key, str) else key)
    if raw is None:
        raise KeyError(key)
    return pickle.loads(raw)


def read_splits(path=DEFAULT_DATA):
    manifest = Path(path).parent / "splits.csv"
    groups = {s: [] for s in ("train", "val", "test")}
    seen = set()
    with manifest.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in seen:
                raise ValueError(f"Duplicate split ID: {row['id']}")
            seen.add(row["id"])
            groups[row["split"]].append(row["id"])
    return groups, hashlib.sha256(manifest.read_bytes()).hexdigest()


def prepare_chemistry(be, *, identifier="input", edge_order=3):
    """Losslessly retain ordered BE entries and counting-mask directionality."""
    z = torch.tensor([Chem.GetPeriodicTable().GetAtomicNumber(e) for e in be["E"]])
    raw_b = np.asarray(be["B"])
    raw_m = np.asarray(be["electron_count_mask"])
    n = len(z)
    if raw_b.shape != (n, n) or raw_m.shape != (n, n) or not n:
        raise ValueError("Invalid BE shape")
    if not np.isfinite(raw_b).all() or not np.array_equal(raw_b, raw_b.astype(int)):
        raise ValueError("BE must contain finite integer values")
    if (raw_b < 0).any() or (raw_b > 32).any() or not np.isin(raw_m, [0, 1]).all():
        raise ValueError("Out-of-domain BE or electron-count mask")
    if not 1 <= edge_order <= 3:
        raise ValueError("Supported graph extension orders: 1..3")
    b = torch.tensor(raw_b, dtype=torch.long)
    mask = torch.tensor(raw_m, dtype=torch.long)
    adj = (b > 0) | (b.T > 0)
    adj.fill_diagonal_(False)
    reached = torch.eye(n, dtype=torch.bool)
    frontier = reached.clone()
    hops = torch.zeros(n, n, dtype=torch.long)
    for k in range(1, edge_order + 1):
        frontier = (frontier.float() @ adj.float()) > 0
        fresh = frontier & ~reached
        hops[fresh] = k
        reached |= fresh
    # Every ordered pair is available for the dynamic radius graph; chemistry
    # hops use ONLY BE. There is no nearest-neighbor limit or atom truncation.
    i, j = (~torch.eye(n, dtype=torch.bool)).nonzero(as_tuple=True)
    pair = torch.stack([b[i, j], b[j, i], mask[i, j], mask[j, i], hops[i, j]], -1)
    q = float(be["Q"])
    if not np.isfinite(q):
        raise ValueError("Nonfinite charge")
    return dict(
        id=identifier,
        symbols=tuple(be["E"]),
        elements=z,
        diagonal=b.diagonal().clone(),
        charge=q,
        edge_index=torch.stack([i, j]),
        pair_features=pair,
    )


class GeoDiffDataset(Dataset):
    def __init__(self, path=DEFAULT_DATA, split="train", edge_order=3):
        self.path = str(Path(path).resolve())
        self.split = split
        self.edge_order = edge_order
        groups, self.split_sha256 = read_splits(path)
        self.keys = groups[split]

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        record = read_record(self.path, key)
        if record["id"] != key or record["split"] != self.split:
            raise ValueError(f"{key}: split/record mismatch")
        be = record["targets"]["tmc_be"]
        row = prepare_chemistry(be, identifier=key, edge_order=self.edge_order)
        symbols, xyz = read_xyz(Path(self.path).parent / record["xyz_path"])
        if list(symbols) != list(row["symbols"]) or xyz.shape != (len(symbols), 3):
            raise ValueError(f"{key}: XYZ atom order mismatch")
        if not np.isfinite(xyz).all():
            raise ValueError(f"{key}: nonfinite coordinates")
        xyz = xyz.astype(np.float32)
        row["target_coordinates"] = torch.from_numpy(xyz - xyz.mean(0, keepdims=True))
        return row


@dataclass(frozen=True)
class GeoDiffCondition:
    elements: torch.Tensor
    diagonal: torch.Tensor
    charge: torch.Tensor
    edge_index: torch.Tensor
    pair_features: torch.Tensor
    batch: torch.Tensor
    counts: torch.Tensor
    ids: tuple
    symbols: tuple

    def to(self, device):
        return type(self)(
            **{
                f.name: getattr(self, f.name).to(device)
                if isinstance(getattr(self, f.name), torch.Tensor)
                else getattr(self, f.name)
                for f in fields(self)
            }
        )


def collate_conditions(rows):
    """Works for inference rows that contain no target coordinates at all."""
    if not rows:
        raise ValueError("Empty batch")
    counts = torch.tensor([len(r["elements"]) for r in rows])
    offsets = counts.cumsum(0) - counts
    return GeoDiffCondition(
        elements=torch.cat([r["elements"] for r in rows]),
        diagonal=torch.cat([r["diagonal"] for r in rows]),
        charge=torch.tensor([r["charge"] for r in rows], dtype=torch.float32),
        edge_index=torch.cat([r["edge_index"] + off for r, off in zip(rows, offsets)], 1),
        pair_features=torch.cat([r["pair_features"] for r in rows]),
        batch=torch.repeat_interleave(torch.arange(len(rows)), counts),
        counts=counts,
        ids=tuple(r["id"] for r in rows),
        symbols=tuple(r["symbols"] for r in rows),
    )


def collate_geodiff(rows):
    return collate_conditions(rows), torch.cat([r["target_coordinates"] for r in rows])
