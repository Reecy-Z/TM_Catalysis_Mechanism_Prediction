"""Complete BE is a CONDITION; only XYZ is a supervised target in this task.

Reuse existing LMDB and splits read-only. The complete matrix stored under the
historical targets.tmc_be field is explicitly promoted to an input condition.
Internal masking is used only for legacy metadata/validation. AlphaTMC 1
receives complete_be directly in static A/B; masked_be is not a model input.
"""

import os
import pickle
from pathlib import Path
import lmdb
import numpy as np
import torch
from .chemistry_mask import mask_be
from .coordination_discrete_data import CoordinationMaskedDataset, _READ_ENVS, prepare_record
from .coordination_discrete_flow import CoordinationVocabulary, instantiate
from .coordination_joint_data import collate_joint
from .xyz_io import read_xyz


def prepare_complete_condition(complete_be, *, identifier="input", vocabulary=None):
    vocabulary = vocabulary or CoordinationVocabulary()
    masked, _ = mask_be(complete_be, full_hydrogens=True)
    row = prepare_record({"id": identifier, "tmc_be": masked}, vocabulary)
    row["known_states"] = vocabulary.encode_target(complete_be)
    row["complete_be"] = torch.tensor(complete_be["B"], dtype=torch.long)
    restored = instantiate(
        row["masked_be"][None],
        row["known_states"][None],
        torch.tensor([row["metal_index"]]),
        row["candidate_mask"][None],
        vocabulary,
    )[0]
    if not torch.equal(restored, row["complete_be"]):
        raise ValueError(f"{identifier}: complete TMC-BE cannot be reconstructed exactly")
    return row


class FixedCoordinationDataset(CoordinationMaskedDataset):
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
        if record.get("ch_strip"):
            raise ValueError("Coordinate-only full-H task cannot accept CH-folded records")
        # Fail closed if a masked record has no complete condition.
        complete = record["targets"]["tmc_be"]
        result = prepare_complete_condition(complete, identifier=record["id"], vocabulary=self.vocabulary)
        symbols, xyz = read_xyz(Path(self.path).parent / record["xyz_path"])
        if symbols != complete["E"] or xyz.shape != (len(symbols), 3) or not np.isfinite(xyz).all():
            raise ValueError(f"{record['id']}: invalid XYZ / complete-BE atom order")
        xyz = xyz.astype(np.float32, copy=True)
        xyz -= xyz.mean(0, keepdims=True)
        result["target_coordinates"] = torch.from_numpy(xyz)
        return result


def collate_fixed_coordinates(records, *, vocabulary=None):
    vocabulary = vocabulary or CoordinationVocabulary()
    batch = collate_joint(records, vocabulary=vocabulary)
    batch["known_states"] = torch.full_like(batch["elements"], vocabulary.mask_id)
    batch["complete_be"] = torch.zeros_like(batch["masked_be"])
    for i, row in enumerate(records):
        n = len(row["elements"])
        batch["known_states"][i, :n] = row["known_states"]
        batch["complete_be"][i, :n, :n] = row["complete_be"]
    if "target_states" in batch or "target_be" in batch:
        raise ValueError(
            "Coordinate-only records must distinguish known conditions from classification targets"
        )
    return batch
