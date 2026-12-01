"""Mapped product bond types. Codes retain both TMC-BE donation entries, including multicentre contacts."""

import csv, json, lmdb, pickle, zlib
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.sparse.csgraph import connected_components
from rdkit import Chem
from baseline.G2S.model.g2s_author_data import mol_from_state, valences
from EditTMC.model.runtime.conservative_graph_data import endpoint_state
from AlphaTMC.model.runtime.constants import TM_SET
import os

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(os.environ.get("WLDN_RUN", "runs/wldn")).resolve()


def invert(c):
    return c // 100 * 100 + c % 10 * 10 + c // 10 % 10


def types(s):
    return (100 * s.covalent + 10 * s.directional + s.directional.T).astype(np.int16)


def edge_list(a):
    i, j = np.where(np.triu(a, 1))
    return np.column_stack((i, j, a[i, j])).astype(np.int16)


def dense(n, edges):
    a = np.zeros((n, n), np.int16)
    if len(edges):
        i, j, c = edges.T
        a[i, j] = c
        a[j, i] = invert(c)
    return a


def labeled_endpoint(state):
    r = types(state)
    mol = mol_from_state(state)
    cov = Chem.RWMol(mol)
    for i, j, c in edge_list(r):
        if c < 100:
            cov.RemoveBond(int(i), int(j))
    cov = cov.GetMol()
    cov.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(cov)
    Chem.SetAromaticity(cov)
    Chem.SetConjugation(cov)
    for bond in cov.GetBonds():
        if bond.GetIsAromatic():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            r[i, j] = 400 + r[i, j] % 100
            r[j, i] = invert(r[i, j])
    return r, mol, cov


def prepare_one(item):
    ident, split, blob = item
    p = json.loads(zlib.decompress(blob))
    s, t = [endpoint_state(p[k])[0] for k in ("reactant", "product")]
    assert s.symbols == t.symbols
    r, mol, cov = labeled_endpoint(s)
    prod = labeled_endpoint(t)[0]
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    deg = (r > 0).sum(1)
    charge = np.array([valences()[sym] for sym in s.symbols]) - s.diagonal - s.covalent.sum(1)
    arom = np.array([a.GetIsAromatic() for a in cov.GetAtoms()])
    ring = np.zeros_like(r)
    conj = ring.copy()
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ring[i, j] = ring[j, i] = b.IsInRing()
    for b in cov.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        conj[i, j] = conj[j, i] = b.GetIsConjugated()
    flags = [sym in TM_SET for sym in s.symbols]
    ni, nj = np.triu_indices(len(z), 1)
    diff = r[ni, nj] != prod[ni, nj]
    ed = edge_list(r)
    i, j = ed[:, :2].T
    return dict(
        id=ident,
        split=split,
        z=z.astype(np.int16),
        metal=np.array(flags),
        atom=np.stack([z, deg, s.covalent.sum(1), arom, charge], 1).astype(np.int16),
        source=ed,
        ring=ring[i, j].astype(bool),
        conj=conj[i, j].astype(bool),
        component=connected_components((r > 0), directed=False)[1].astype(np.int16),
        target=edge_list(prod),
        gold=np.stack((ni[diff], nj[diff], prod[ni[diff], nj[diff]]), 1).astype(np.int16),
    )
