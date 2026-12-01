"""Explicit-H, Kekule SMILES with only a typed directional-bond extension.

Atoms use ordinary SMILES bracket charges; no separate diagonal-electron or
total-charge tokens. q_i = neutral_valence_i - d_i - sum_j C_ij is invertible.
The <Da,b> extension is necessary to retain asymmetric/multicentre TMC donation
weights. This is documented G2S+H-TMC adaptation, not unmodified organic SMILES.
"""

import ast
import re
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import torch
from rdkit import Chem
from scipy.sparse.csgraph import shortest_path
from EditTMC.model.runtime.conservative_edits import ElectronicState
from .g2s_tmc_data import walk
from .g2s_author_runtime import initialize

SPECIAL = ["_PAD", "_SOS", "_EOS", "_UNK"]
BT = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


@lru_cache(None)
def valences():
    from EditTMC.model.runtime.ring_rules import VALENCE

    return VALENCE


def mol_from_state(s):
    vals = valences()
    mol = Chem.RWMol()
    charges = [vals[z] - int(d) - int(c) for z, d, c in zip(s.symbols, s.diagonal, s.covalent.sum(1))]
    if sum(charges) != s.charge:
        raise ValueError("Inconsistent electron total / charge")
    for z, q in zip(s.symbols, charges):
        a = Chem.Atom(z)
        a.SetNoImplicit(True)
        a.SetFormalCharge(q)
        mol.AddAtom(a)
    for i in range(s.n_atoms):
        for j in range(i + 1, s.n_atoms):
            c = int(s.covalent[i, j])
            a = int(s.directional[i, j])
            b = int(s.directional[j, i])
            if c:
                mol.AddBond(i, j, BT[c])
            elif a or b:
                if a and b:
                    mol.AddBond(i, j, Chem.BondType.ZERO)
                elif a:
                    mol.AddBond(i, j, Chem.BondType.DATIVE)
                else:
                    mol.AddBond(j, i, Chem.BondType.DATIVE)
    m = mol.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(m)
    return m


def serialize(s):
    m = mol_from_state(s)
    smiles = Chem.MolToSmiles(m, canonical=True, allHsExplicit=True, kekuleSmiles=True)
    order = list(ast.literal_eval(m.GetProp("_smilesAtomOutputOrder")))
    raw = re.findall(r"\[[^\]]+\]|->|<-|%\d\d|.", smiles)
    original_len = len(raw)
    atoms, edges = walk(raw, lambda t: t.startswith("["))
    assert len(atoms) == s.n_atoms
    for i, j, k in edges:
        oi, oj = order[i], order[j]
        if not s.covalent[oi, oj]:
            assert k < original_len
            raw[k] = f"<D{int(s.directional[oi, oj])},{int(s.directional[oj, oi])}>"
    return raw[:original_len], order


def deserialize(tokens):
    tokens = list(tokens)
    if "_EOS" in tokens:
        tokens = tokens[: tokens.index("_EOS")]
    atoms, edges = walk(tokens, lambda t: t.startswith("["))
    symbols = []
    charges = []
    for t in atoms:
        match = re.fullmatch(r"\[([A-Z][a-z]?)([+-]\d*)?\]", t)
        if not match:
            raise ValueError("Unsupported atom token " + t)
        z, q = match.groups()
        symbols.append(z)
        charges.append(0 if not q else (1 if q[0] == "+" else -1) * int(q[1:] or "1"))
    n = len(atoms)
    c = np.zeros((n, n), np.int64)
    d = c.copy()
    seen = set()
    for i, j, k in edges:
        pair = tuple(sorted((i, j)))
        if i == j or pair in seen:
            raise ValueError("Duplicate or self edge")
        seen.add(pair)
        t = tokens[k]
        if t in ["-", "=", "#"]:
            c[i, j] = c[j, i] = {"-": 1, "=": 2, "#": 3}[t]
        else:
            match = re.fullmatch(r"<D(\d+),(\d+)>", t)
            if not match:
                raise ValueError("Invalid bond " + t)
            a, b = map(int, match.groups())
            if a + b == 0 or max(a, b) > 8:
                raise ValueError("Invalid donation")
            d[i, j] = a
            d[j, i] = b
    diag = np.array([valences()[z] - q for z, q in zip(symbols, charges)], np.int64) - c.sum(1)
    return ElectronicState(tuple(symbols), sum(charges), c, diag, d)


def graph_features(s):
    initialize()
    from utils.chem_utils import get_atom_features_sparse, ATOM_FDIM, get_bond_features

    m = mol_from_state(s)
    # Hybridization/conjugation on the covalent graph, without enforcing RDKit's
    # organic valence model on transition metals. No aromatic re-kekulization.
    cov = Chem.RWMol(m)
    for bond in list(m.GetBonds()):
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if not s.covalent[i, j]:
            cov.RemoveBond(i, j)
    cov = cov.GetMol()
    cov.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(cov)
    Chem.SetConjugation(cov)
    Chem.SetHybridization(cov)
    # Keep the author's feature groups, extending physical element/charge
    # alphabets instead of mapping unfamiliar transition metals to "unk".
    dims = list(ATOM_FDIM)
    dims[0] = 118
    dims[2] = 33
    features = []
    for i, a in enumerate(m.GetAtoms()):
        f = get_atom_features_sparse(cov.GetAtomWithIdx(i))
        f[0] = a.GetAtomicNum() - 1
        f[1] = min(a.GetDegree(), 9)
        q = a.GetFormalCharge()
        if not -16 <= q <= 16:
            raise ValueError("Charge outside declared feature alphabet")
        f[2] = q + 16
        features.append(np.concatenate([np.eye(w, dtype=np.float32)[v] for w, v in zip(dims, f)]))
    adj = (s.covalent + s.directional + s.directional.T) > 0
    ij = np.argwhere(adj)
    ef = []
    for i, j in ij:
        bond = (cov if s.covalent[i, j] else m).GetBondBetweenAtoms(int(i), int(j))
        base = get_bond_features(bond)
        # The extra directed one-hots distinguish 1+1 donation and ordinary LP.
        ef.append(np.r_[base, np.eye(9)[s.directional[i, j]], np.eye(9)[s.directional[j, i]]])
    dist = shortest_path(adj, directed=False, unweighted=True)
    distances = np.where(np.isinf(dist), 10, np.where(dist >= 15, 9, np.minimum(dist, 8))).astype(np.int64)
    incoming = [[] for _ in range(s.n_atoms)]
    for k, (i, j) in enumerate(ij):
        incoming[j].append(k)
    return dict(
        fnode=np.asarray(features, np.float32),
        edges=ij.astype(np.int64),
        fe=np.asarray(ef, np.float32).reshape(-1, 27),
        incoming=incoming,
        bgraph=[[k for k in incoming[i] if ij[k, 0] != j] for i, j in ij],
        distances=distances,
    )


def collate(rows, vocab, device, targets=True):
    node_dim = rows[0]["graph"]["fnode"].shape[1]
    edge_dim = 27
    fn = [np.zeros((1, node_dim), np.float32)]
    fm = [np.zeros((1, edge_dim + 2), np.float32)]
    ag = [[]]
    bg = [[]]
    scopes = []
    no = 1
    eo = 1
    n = max(len(r["graph"]["fnode"]) for r in rows)
    distances = np.full((len(rows), n, n), 11, np.int64)
    # Inference must not read P length or tokens.
    targets_list = (
        [r["target"] + [vocab["_EOS"]] for r in rows] if targets else [[vocab["_EOS"]] for _ in rows]
    )
    target = np.full((len(rows), max(map(len, targets_list))), vocab["_PAD"], np.int64)
    for k, r in enumerate(rows):
        g = r["graph"]
        m = len(g["fnode"])
        fn.append(g["fnode"])
        fm.append(np.concatenate([g["edges"] + no, g["fe"]], 1))
        ag.extend([[v + eo for v in x] for x in g["incoming"]])
        bg.extend([[v + eo for v in x] for x in g["bgraph"]])
        scopes.append([(no, m)])
        distances[k, :m, :m] = g["distances"]
        target[k, : len(targets_list[k])] = targets_list[k]
        no += m
        eo += len(g["fe"])

    def pad(xs):
        out = np.zeros((len(xs), max(1, max(map(len, xs)))), np.int64)
        for i, x in enumerate(xs):
            out[i, : len(x)] = x
        return torch.as_tensor(out, device=device)

    return SimpleNamespace(
        fnode=torch.tensor(np.concatenate(fn), device=device),
        fmess=torch.tensor(np.concatenate(fm), dtype=torch.float32, device=device),
        agraph=pad(ag),
        bgraph=pad(bg),
        atom_scope=scopes,
        distances=torch.tensor(distances, device=device),
        tgt_token_ids=torch.tensor(target, device=device),
    )
