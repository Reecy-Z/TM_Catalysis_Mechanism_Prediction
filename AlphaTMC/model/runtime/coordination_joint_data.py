"""Paired masked chemistry and coordinate targets for joint generation.

The model input whitelist is inherited from the discrete task. XYZ and complete
BE remain targets. Ring metadata uses only the masked ligand connectivity.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch

from .coordination_discrete_data import (
    CoordinationMaskedDataset,
    _READ_ENVS,
    prepare_record,
    collate_coordination,
    model_inputs,
)
from AlphaTMC.model.primitives import prepare_ligand_ring_shape_metadata
from .xyz_io import read_xyz


class CoordinationJointDataset(CoordinationMaskedDataset):
    def __getitem__(self, index):
        if self.env is None:
            key = (os.getpid(), self.path)
            if key not in _READ_ENVS:
                _READ_ENVS[key] = lmdb.open(
                    self.path, readonly=True, lock=False, readahead=False, subdir=Path(self.path).is_dir()
                )
            self.env = _READ_ENVS[key]
        with self.env.begin() as txn:
            record = pickle.loads(txn.get(self.keys[index]))
        result = prepare_record(record, self.vocabulary)
        symbols, xyz = read_xyz(Path(self.path).parent / record["xyz_path"])
        if symbols != record["tmc_be"]["E"] or xyz.shape != (len(symbols), 3):
            raise ValueError(f"{record['id']}: XYZ / BE atom-order mismatch")
        if not np.isfinite(xyz).all():
            raise ValueError(f"{record['id']}: nonfinite coordinate target")
        xyz = xyz.astype(np.float32, copy=True)
        xyz -= xyz.mean(0, keepdims=True)
        result["target_coordinates"] = torch.from_numpy(xyz)
        return result


def collate_joint(records, *, vocabulary=None):
    batch = collate_coordination(records, vocabulary=vocabulary)
    b, n = batch["elements"].shape
    coordinates = torch.zeros(b, n, 3)
    for i, row in enumerate(records):
        coordinates[i, : len(row["elements"])] = row["target_coordinates"]
    batch["target_coordinates"] = coordinates
    covalent = torch.minimum(batch["masked_be"], batch["masked_be"].transpose(1, 2)).clone()
    covalent.diagonal(dim1=1, dim2=2).zero_()
    batch["ring_metadata"] = prepare_ligand_ring_shape_metadata(
        batch["elements"], covalent, batch["atom_mask"]
    )
    return batch


def to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    return batch


__all__ = ["CoordinationJointDataset", "collate_joint", "to_device", "model_inputs"]
