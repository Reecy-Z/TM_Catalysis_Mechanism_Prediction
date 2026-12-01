"""ConfGF's static 1/2/3-hop graph; original full-H splits and complete TMC-BE.

Reuse the audited GeoDiff chemistry reader, NOT its dynamic radius graph/model.
Conditions contain no target coordinates. No hydrogens or atoms are removed.
"""

from baseline.GeoDiff.model.data import (
    DEFAULT_DATA,
    GeoDiffDataset,
    GeoDiffCondition,
    prepare_chemistry,
    read_record,
    read_splits,
    collate_conditions as _collate,
)


def static_graph(row):
    row = dict(row)
    keep = row["pair_features"][:, 4] > 0
    row["edge_index"] = row["edge_index"][:, keep]
    row["pair_features"] = row["pair_features"][keep]
    return row


class ConfGFDataset(GeoDiffDataset):
    def __getitem__(self, index):
        return static_graph(super().__getitem__(index))


def collate_conditions(rows):
    return _collate([static_graph(row) for row in rows])


def collate_confgf(rows):
    import torch

    return collate_conditions(rows), torch.cat([r["target_coordinates"] for r in rows])
