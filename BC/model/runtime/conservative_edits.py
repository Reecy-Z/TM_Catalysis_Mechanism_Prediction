"""Integer, electron-conserving TMC-BE edits shared by denoising and reactions.

This is a representation-level algebra, not a chemical valence oracle or a
physical mechanism.  Counted covalent entries and uncounted directed entries
are explicitly typed by ``electron_count_mask``; numerical symmetry never
determines their meaning.  The total counted electron number is invariant,
but an individual atom's electron ledger is allowed to change.

The finite action alphabet is homolytic covalent +/-1, diagonal electron
transfer i->j, and directed +/-1.  Heterolysis is composed from a covalent cut
and a transfer.  Every accepted primitive is an atomic transaction.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Mapping

import numpy as np


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _int_array(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be an integer array of shape {shape}")
    if np.any(array < 0):
        raise ValueError(f"{name} must be nonnegative")
    if np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} exceeds int64 range")
    return array.astype(np.int64, copy=True)


@dataclass(frozen=True)
class EditAction:
    kind: str
    i: int
    j: int
    delta: int = 1

    def __post_init__(self):
        if self.kind not in {"covalent", "transfer", "directional"}:
            raise ValueError(f"Unknown edit kind: {self.kind}")
        for name in ("i", "j", "delta"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if self.i < 0 or self.j < 0 or self.i == self.j:
            raise ValueError("Edit endpoints must be different nonnegative indices")
        if self.kind == "transfer":
            if self.delta != 1:
                raise ValueError("Transfer moves one electron from i to j")
        elif self.delta not in {-1, 1}:
            raise ValueError("Covalent/directional edits change one integer unit")
        if self.kind == "covalent" and self.i >= self.j:
            raise ValueError("Covalent endpoints must be canonical: i < j")

    def inverse(self):
        if self.kind == "transfer":
            return EditAction("transfer", self.j, self.i)
        return EditAction(self.kind, self.i, self.j, -self.delta)


@dataclass
class ElectronicState:
    symbols: tuple[str, ...]
    charge: int
    covalent: np.ndarray
    diagonal: np.ndarray
    directional: np.ndarray
    atom_order: tuple | None = None

    def __post_init__(self):
        self.symbols = tuple(self.symbols)
        self.charge = _integer(self.charge, "charge")
        n = len(self.symbols)
        self.covalent = _int_array(self.covalent, (n, n), "covalent")
        self.diagonal = _int_array(self.diagonal, (n,), "diagonal")
        self.directional = _int_array(self.directional, (n, n), "directional")
        if self.atom_order is not None:
            self.atom_order = tuple(self.atom_order)
        self.validate()

    @property
    def n_atoms(self):
        return len(self.symbols)

    def validate(self):
        n = self.n_atoms
        if not n or not all(isinstance(s, str) and s for s in self.symbols):
            raise ValueError("Nonempty ordered atom symbols are required")
        _integer(self.charge, "charge")
        for array, shape, name in (
            (self.covalent, (n, n), "covalent"),
            (self.diagonal, (n,), "diagonal"),
            (self.directional, (n, n), "directional"),
        ):
            if array.shape != shape or not np.issubdtype(array.dtype, np.integer) or np.any(array < 0):
                raise ValueError(f"Invalid {name}: nonnegative integer shape {shape} required")
        if not np.array_equal(self.covalent, self.covalent.T):
            raise ValueError("Covalent entries must be symmetric")
        if np.any(np.diag(self.covalent)) or np.any(np.diag(self.directional)):
            raise ValueError("Only the separate diagonal vector stores on-atom electrons")
        if np.any((self.covalent > 0) & ((self.directional + self.directional.T) > 0)):
            raise ValueError("A pair cannot simultaneously be covalent and directional")
        if self.atom_order is not None and len(self.atom_order) != n:
            raise ValueError("atom_order must have one entry per atom")
        return self

    def electron_total(self):
        # Python integer sums avoid overflow in the conservation check itself.
        return sum(map(int, self.diagonal)) + 2 * sum(
            map(int, self.covalent[np.triu_indices(self.n_atoms, 1)])
        )

    def atom_ledger(self):
        return self.diagonal + self.covalent.sum(axis=1)

    def copy(self):
        return ElectronicState(
            self.symbols, self.charge, self.covalent, self.diagonal, self.directional, self.atom_order
        )

    @classmethod
    def from_tmc_be(cls, be: Mapping, symbols=None, charge=None):
        """Parse explicit counted/uncounted types, without copying source labels.

        Reaction records may keep E/Q on their endpoint object instead of in
        the BE dictionary, hence the explicit fallback arguments.  If both are
        provided they must agree.  B/mask floating point values are rejected,
        including numerically integral floats, rather than silently rounded.
        """
        if "E" in be and symbols is not None and tuple(be["E"]) != tuple(symbols):
            raise ValueError("Conflicting atom symbols")
        symbols = tuple(be["E"] if "E" in be else (() if symbols is None else symbols))
        if "Q" in be and charge is not None and be["Q"] != charge:
            raise ValueError("Conflicting total charge")
        charge = be.get("Q", 0 if charge is None else charge)
        n = len(symbols)
        if "electron_count_mask" not in be:
            raise ValueError("Explicit electron_count_mask is required; relation types cannot be inferred")
        b = _int_array(be["B"], (n, n), "B")
        mask = _int_array(be["electron_count_mask"], (n, n), "electron_count_mask")
        if np.any(mask > 1) or not np.all(np.diag(mask) == 1):
            raise ValueError("Counting mask must be binary and count every diagonal")
        c = b * mask
        d = np.diag(b).copy()
        np.fill_diagonal(c, 0)
        directional = b * (1 - mask)
        np.fill_diagonal(directional, 0)
        return cls(
            symbols, charge, c, d, directional, tuple(be["atom_order"]) if "atom_order" in be else None
        )

    def to_tmc_be(self):
        """Return a fresh safe condition; do not inherit CBC/OS/spin labels."""
        self.validate()
        b = self.covalent + self.directional
        np.fill_diagonal(b, self.diagonal)
        mask = (self.covalent > 0).astype(np.int64)
        np.fill_diagonal(mask, 1)
        result = {
            "E": list(self.symbols),
            "Q": self.charge,
            "B": b.tolist(),
            "electron_count_mask": mask.tolist(),
        }
        if self.atom_order is not None:
            result["atom_order"] = list(self.atom_order)
        return result
