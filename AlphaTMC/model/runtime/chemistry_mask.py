"""Electron-conserving homolytic coordination masking; all-H supported."""

import numpy as np
from .constants import TM_SET

VERSION = "metal_ligand_homolytic_mask_v1"


def mask_be(be, *, full_hydrogens=False):
    b = np.asarray(be["B"], dtype=np.int64)
    n = len(be["E"])
    assert b.shape == (n, n) and np.all(b >= 0)
    count = np.asarray(be["electron_count_mask"], dtype=np.int64)
    assert count.shape == b.shape
    metal = np.array([s in TM_SET for s in be["E"]], dtype=bool)
    cross = metal[:, None] ^ metal[None, :]
    # Opposing L and Z entries can coexist on the same atom pair. The
    # electron-count mask, rather than min(Bij, Bji), identifies true covalency.
    counted = b * count
    assert np.array_equal((counted * cross), (counted * cross).T)
    cov = counted.copy()
    np.fill_diagonal(cov, 0)
    returned = (cov * cross).sum(axis=1)
    masked = b.copy()
    masked[cross] = 0
    masked[np.diag_indices(n)] += returned
    masked_count = count.copy()
    masked_count[cross] = 0
    before = int((b * count).sum())
    after = int((masked * masked_count).sum())
    assert before == after, (before, after)
    expected = int(be["validation"]["expected_valence_electrons"])
    assert before == expected
    assert np.all(masked[cross] == 0)
    off = ~cross & ~np.eye(n, dtype=bool)
    assert np.array_equal(masked[off], b[off])
    assert np.array_equal(masked.diagonal() - b.diagonal(), returned)
    out = {
        "Q": be["Q"],
        "E": be["E"],
        "atom_order": be["atom_order"],
        "B": masked.tolist(),
        "electron_count_mask": masked_count.tolist(),
        "representation": VERSION,
        "diagonal_semantics": "fragment nonbonding electron count including homolytically returned electrons; "
        + ("all original H retained explicitly" if full_hydrogens else "CH folding retained"),
        "validation": {
            "electron_conservation": "passed",
            "counted_matrix_electrons": after,
            "expected_valence_electrons": expected,
            "integer_matrix": True,
        },
    }
    stats = {
        "covalent_edges_removed": int(np.count_nonzero(np.triu((cov > 0) & cross, 1))),
        "directed_entries_removed": int(np.count_nonzero((b > 0) & (count == 0) & cross)),
        "returned_electrons": int(returned.sum()),
        "max_diagonal": int(masked.diagonal().max()),
        "max_metal_diagonal": int(masked.diagonal()[metal].max()) if metal.any() else 0,
    }
    return out, stats
