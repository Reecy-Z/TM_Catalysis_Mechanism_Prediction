"""XYZ file I/O and coordinate preprocessing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .constants import TM_SET


def normalize_symbol(raw: str) -> str:
    raw = raw.strip()
    if not raw:
        raise ValueError("empty element symbol")
    if len(raw) == 1:
        return raw.upper()
    return raw[0].upper() + raw[1:].lower()


def read_xyz(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Return element symbols and coordinates shaped (N, 3) float32."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        raise ValueError(f"empty XYZ file: {path}")

    n = int(lines[0].strip().split()[0])
    if n <= 0:
        raise ValueError(f"{path}: atom count must be positive, got {n}")
    if len(lines) < 2 + n:
        raise ValueError(f"{path}: expected at least {2 + n} lines, got {len(lines)}")

    atoms: list[str] = []
    coords = np.zeros((n, 3), dtype=np.float32)
    for k in range(n):
        parts = lines[2 + k].split()
        if len(parts) < 4:
            raise ValueError(f"{path}: line {3 + k}: expected element + x y z")
        atoms.append(normalize_symbol(parts[0]))
        coords[k] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return atoms, coords


def find_metal_indices(atoms: list[str]) -> list[int]:
    return [i for i, sym in enumerate(atoms) if sym in TM_SET]


def center_coords(
    coords: np.ndarray,
    atoms: list[str],
    *,
    mode: str = "metal",
) -> tuple[np.ndarray, int]:
    """
    Center coordinates and return (centered_coords, center_atom_index).

    mode='metal': center on the first transition-metal atom.
    mode='centroid': center on the whole-molecule centroid.
    """
    coords = coords.astype(np.float32, copy=True)
    if mode == "centroid":
        center = coords.mean(axis=0)
        coords -= center
        return coords, -1

    metals = find_metal_indices(atoms)
    if not metals:
        center = coords.mean(axis=0)
        coords -= center
        return coords, -1

    center_idx = metals[0]
    coords -= coords[center_idx]
    return coords, center_idx


def pairwise_distances(coords: np.ndarray, i: int, js: list[int]) -> list[float]:
    ci = coords[i]
    return [float(math.dist(ci, coords[j])) for j in js]
