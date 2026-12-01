"""Masked-only chemical inputs; original BE is used exclusively for targets.

No XYZ or SMILES is read. Ring membership and ligand components are computed
on the metal-free masked graph on CPU, once per collated example.
"""

from __future__ import annotations

import pickle
import os
import csv
from pathlib import Path

import lmdb
import numpy as np
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from .constants import TM_SET
from .coordination_discrete_flow import CoordinationVocabulary
from AlphaTMC.model.primitives import ligand_ring_membership


def chemical_topology(elements, matrix):
    """Return single-metal index, metal-free component IDs, and ring flags."""
    periodic = Chem.GetPeriodicTable()
    metals = [i for i, z in enumerate(elements.tolist()) if periodic.GetElementSymbol(z) in TM_SET]
    if len(metals) != 1:
        raise ValueError("Exactly one metal required")
    metal = metals[0]
    cov = torch.minimum(matrix, matrix.T).clone()
    cov.fill_diagonal_(0)
    if bool((matrix[metal].clone().index_fill(0, torch.tensor([metal]), 0) != 0).any()) or bool(
        (matrix[:, metal].clone().index_fill(0, torch.tensor([metal]), 0) != 0).any()
    ):
        raise ValueError("Static input contains unmasked metal-ligand entries")
    assigned = torch.full_like(elements, -1)
    assigned[metal] = 0
    group = 1
    for root in range(len(elements)):
        if int(assigned[root]) >= 0:
            continue
        assigned[root] = group
        frontier = [root]
        while frontier:
            i = frontier.pop()
            for j in (cov[i] > 0).nonzero().flatten().tolist():
                if j != metal and int(assigned[j]) < 0:
                    assigned[j] = group
                    frontier.append(j)
        group += 1
    ring = ligand_ring_membership(
        elements[None], cov[None], torch.ones_like(elements[None], dtype=torch.bool)
    )[0]
    return metal, assigned, ring


_READ_ENVS = {}


class CoordinationMaskedDataset(Dataset):
    def __init__(self, path, split=None, *, vocabulary=None):
        self.path = str(Path(path).resolve())
        self.vocabulary = vocabulary or CoordinationVocabulary()
        self.env = None
        env = lmdb.open(self.path, readonly=True, lock=False, subdir=Path(self.path).is_dir())
        split_path = Path(self.path).parent / "splits.csv"
        selected = None
        if split is not None:
            with split_path.open(newline="") as f:
                selected = {r["id"] for r in csv.DictReader(f) if r["split"] == split}
        with env.begin() as txn:
            self.keys = [
                key
                for key in txn.cursor().iternext(keys=True, values=False)
                if selected is None or key.decode() in selected
            ]
        env.close()

    def __len__(self):
        return len(self.keys)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["env"] = None
        return state

    def __getitem__(self, index):
        if self.env is None:
            cache_key = (os.getpid(), self.path)
            if cache_key not in _READ_ENVS:
                _READ_ENVS[cache_key] = lmdb.open(
                    self.path, readonly=True, lock=False, readahead=False, subdir=Path(self.path).is_dir()
                )
            self.env = _READ_ENVS[cache_key]
        with self.env.begin() as txn:
            record = pickle.loads(txn.get(self.keys[index]))
        return prepare_record(record, self.vocabulary)


def prepare_record(record, vocabulary=None):
    vocabulary = vocabulary or CoordinationVocabulary()
    masked = record["tmc_be"]
    periodic = Chem.GetPeriodicTable()
    elements = torch.tensor([periodic.GetAtomicNumber(s) for s in masked["E"]], dtype=torch.long)
    matrix = torch.tensor(masked["B"], dtype=torch.long)
    metal, assigned, ring = chemical_topology(elements, matrix)
    candidate = torch.ones(len(elements), dtype=torch.bool)
    candidate[metal] = False
    result = {
        "id": record["id"],
        "elements": elements,
        "masked_be": matrix,
        "masked_count_mask": torch.tensor(masked["electron_count_mask"], dtype=torch.long),
        "metal_index": metal,
        "atom_to_super": assigned,
        "atom_in_ring": ring,
        "candidate_mask": candidate,
        "total_charge": float(masked["Q"]),
    }
    if "targets" in record:
        target = record["targets"]["tmc_be"]
        result["target_states"] = vocabulary.encode_target(target)
        result["target_be"] = torch.tensor(target["B"], dtype=torch.long)
    return result


def collate_coordination(records, *, vocabulary=None):
    vocabulary = vocabulary or CoordinationVocabulary()
    batch, n = len(records), max(len(r["elements"]) for r in records)
    out = {
        "id": [r["id"] for r in records],
        "elements": torch.zeros(batch, n, dtype=torch.long),
        "masked_be": torch.zeros(batch, n, n, dtype=torch.long),
        "masked_count_mask": torch.zeros(batch, n, n, dtype=torch.long),
        "atom_mask": torch.zeros(batch, n, dtype=torch.bool),
        "candidate_mask": torch.zeros(batch, n, dtype=torch.bool),
        "atom_to_super": torch.full((batch, n), -1, dtype=torch.long),
        "atom_in_ring": torch.zeros(batch, n, dtype=torch.bool),
        "metal_index": torch.tensor([r["metal_index"] for r in records], dtype=torch.long),
        "total_charge": torch.tensor([r["total_charge"] for r in records]),
    }
    has_target = all("target_states" in r for r in records)
    if has_target:
        out["target_states"] = torch.full((batch, n), vocabulary.mask_id, dtype=torch.long)
        out["target_be"] = torch.zeros(batch, n, n, dtype=torch.long)
    for i, r in enumerate(records):
        count = len(r["elements"])
        out["atom_mask"][i, :count] = True
        for name in ("elements", "candidate_mask", "atom_to_super", "atom_in_ring"):
            out[name][i, :count] = r[name]
        for name in ("masked_be", "masked_count_mask"):
            out[name][i, :count, :count] = r[name]
        if has_target:
            out["target_states"][i, :count] = r["target_states"]
            out["target_be"][i, :count, :count] = r["target_be"]
    return out


def model_inputs(batch):
    """Whitelist; labels, complete matrix, XYZ and CBC cannot reach encoder."""
    names = (
        "elements",
        "masked_be",
        "atom_mask",
        "candidate_mask",
        "atom_to_super",
        "atom_in_ring",
        "metal_index",
        "total_charge",
    )
    return {name: batch[name] for name in names}


def to_device(batch, device):
    return {
        name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for name, value in batch.items()
    }
