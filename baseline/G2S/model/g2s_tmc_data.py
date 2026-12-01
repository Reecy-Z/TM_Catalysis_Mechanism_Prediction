"""Lossless G2S-TMC graph/sequence adapter. No coordinates or target mapping.

SMILES topology syntax is retained (branches, ring closures, disconnected
components), with explicit electronic tokens: [C] <e0>, <D1,0>, <Q0>.
This is an extended SMILES alphabet, NOT ordinary chemically sanitized SMILES.
All H are independent atoms. Covalent edges -, =, # are symmetric; <Da,b>
stores both directed entries relative to the written edge. Atom IDs never
appear. RDKit is used only to choose a canonical traversal, not to solve BE.
"""

import ast
import re
import math
import numpy as np
import torch
from rdkit import Chem
from scipy.sparse.csgraph import shortest_path
from EditTMC.model.runtime.conservative_edits import ElectronicState

PAD, BOS, EOS = "<PAD>", "<BOS>", "<EOS>"
SYMBOLS = [Chem.GetPeriodicTable().GetElementSymbol(i) for i in range(1, 119)]
TOKENS = (
    [PAD, BOS, EOS]
    + [f"<Q{i}>" for i in range(-16, 17)]
    + [f"[{s}]" for s in SYMBOLS]
    + [f"<e{i}>" for i in range(33)]
    + ["-", "=", "#", "(", ")", "."]
    + [str(i) if i < 10 else f"%{i:02}" for i in range(100)]
    + [f"<D{i},{j}>" for i in range(9) for j in range(9) if i + j]
)
VOCAB = {s: i for i, s in enumerate(TOKENS)}
NODE_DIM = 119 + 33 + 33 + 33 + 33 + 17
EDGE_DIM = 5 + 9 + 9
BOND = {"-": 1, "=": 2, "#": 3}


def walk(tokens, atom_predicate):
    """Parse SMILES topology; accept equivalent noncanonical spellings.

    The writer emits explicit bonds. The reader also accepts implicit single
    bonds, consistent bond labels at both ring ends, and disconnected branches.
    Bond tokens written at ring opening keep their original orientation.
    Default bonds append backing tokens; caller uses returned token indices.
    """
    atoms = []
    edges = []
    stack = []
    rings = {}
    current = None
    pending = None

    def default_bond():
        tokens.append("-")
        return len(tokens) - 1

    def reverse_bond(t):
        if t.startswith("<D"):
            a, b = t[2:-1].split(",")
            return f"<D{b},{a}>"
        return {"->": "<-", "<-": "->"}.get(t, t)

    for k, t in enumerate(list(tokens)):
        if atom_predicate(t):
            j = len(atoms)
            atoms.append(t)
            if current is not None:
                edges.append((current, j, pending if pending is not None else default_bond()))
            elif pending is not None:
                raise ValueError("Bond without first atom")
            current = j
            pending = None
        elif t == "(":
            if current is None or pending is not None:
                raise ValueError("Bad branch")
            stack.append((current, len(atoms)))
        elif t == ")":
            if not stack or pending is not None or current is None:
                raise ValueError("Bad branch end")
            current, started = stack.pop()
            if len(atoms) == started:
                raise ValueError("Empty branch")
        elif t == ".":
            if current is None or pending is not None:
                raise ValueError("Bad component separator")
            current = None
        elif t.isdigit() or t.startswith("%"):
            if current is None:
                raise ValueError("Ring without atom")
            if t in rings:
                other, old = rings.pop(t)
                if pending is not None and old is not None and tokens[old] != reverse_bond(tokens[pending]):
                    raise ValueError("Conflicting ring bonds")
                if old is not None:
                    edges.append((other, current, old))
                elif pending is not None:
                    edges.append((current, other, pending))
                else:
                    edges.append((current, other, default_bond()))
            else:
                rings[t] = (current, pending)
            pending = None
        else:
            if current is None or pending is not None:
                raise ValueError("Bad bond position")
            pending = k
    if not atoms or current is None or rings or stack or pending is not None:
        raise ValueError("Incomplete topology")
    return atoms, edges


def serialize(state):
    """Return tokens plus original atom indices in output traversal order."""
    mol = Chem.RWMol()
    for s, d in zip(state.symbols, state.diagonal):
        a = Chem.Atom(s)
        a.SetNoImplicit(True)
        a.SetIsotope(int(d) + 1)
        mol.AddAtom(a)
    for i in range(state.n_atoms):
        for j in range(i + 1, state.n_atoms):
            c = int(state.covalent[i, j])
            a = int(state.directional[i, j])
            b = int(state.directional[j, i])
            if c:
                mol.AddBond(
                    i, j, {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[c]
                )
            elif a or b:
                if a and not b:
                    mol.AddBond(i, j, Chem.BondType.DATIVE)
                elif b and not a:
                    mol.AddBond(j, i, Chem.BondType.DATIVE)
                else:
                    mol.AddBond(i, j, Chem.BondType.ZERO)
    mol = mol.GetMol()
    mol.UpdatePropertyCache(strict=False)
    smiles = Chem.MolToSmiles(
        mol, canonical=True, allBondsExplicit=True, allHsExplicit=True, kekuleSmiles=True
    )
    order = list(ast.literal_eval(mol.GetProp("_smilesAtomOutputOrder")))
    raw = re.findall(r"\[[^\]]+\]|->|<-|%\d\d|.", smiles)
    atoms, edges = walk(raw, lambda t: t.startswith("["))
    if len(atoms) != state.n_atoms:
        raise ValueError("Traversal atom mismatch")
    replacements = {}
    for i, j, k in edges:
        oi, oj = order[i], order[j]
        if not state.covalent[oi, oj]:
            replacements[k] = f"<D{state.directional[oi, oj]},{state.directional[oj, oi]}>"
    out = [f"<Q{state.charge}>"]
    idx = 0
    for k, t in enumerate(raw):
        if t.startswith("["):
            old = order[idx]
            idx += 1
            out += [f"[{state.symbols[old]}]", f"<e{state.diagonal[old]}>"]
        else:
            out.append(replacements.get(k, t))
    if any(t not in VOCAB for t in out):
        raise ValueError(f"Out-of-domain token: {set(out) - VOCAB.keys()}")
    return out, order


def deserialize(tokens):
    tokens = list(tokens)
    if EOS in tokens:
        tokens = tokens[: tokens.index(EOS)]
    if not tokens or not re.fullmatch(r"<Q-?\d+>", tokens[0]):
        raise ValueError("Missing charge")
    q = int(tokens[0][2:-1])
    plain = []
    diagonal = []
    symbols = []
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t.startswith("["):
            if t[1:-1] not in SYMBOLS or i + 1 >= len(tokens) or not re.fullmatch(r"<e\d+>", tokens[i + 1]):
                raise ValueError("Missing atom electrons")
            symbols.append(t[1:-1])
            diagonal.append(int(tokens[i + 1][2:-1]))
            plain.append(t)
            i += 2
        else:
            if t not in BOND and t not in ["(", ")", "."] and not re.fullmatch(r"(\d|%\d\d|<D\d+,\d+>)", t):
                raise ValueError("Invalid token")
            plain.append(t)
            i += 1
    _, edges = walk(plain, lambda t: t.startswith("["))
    n = len(symbols)
    c = np.zeros((n, n), np.int64)
    d = c.copy()
    seen = set()
    for i, j, k in edges:
        if i == j or tuple(sorted((i, j))) in seen:
            raise ValueError("Duplicate/self edge")
        seen.add(tuple(sorted((i, j))))
        t = plain[k]
        if t in BOND:
            c[i, j] = c[j, i] = BOND[t]
        else:
            a, b = map(int, t[2:-1].split(","))
            if not a + b or max(a, b) > 8:
                raise ValueError("Invalid donation")
            d[i, j] = a
            d[j, i] = b
    return ElectronicState(tuple(symbols), q, c, np.asarray(diagonal, np.int64), d)


def graph_features(state):
    """R-only features and shortest paths, with disconnected bucket 10."""
    n = state.n_atoms
    z = np.array([Chem.GetPeriodicTable().GetAtomicNumber(s) for s in state.symbols])
    adj = (state.covalent + state.directional + state.directional.T) > 0
    feature_ids = [
        z,
        np.minimum(state.diagonal, 32),
        np.minimum(state.covalent.sum(1), 32),
        np.minimum(adj.sum(1), 32),
        np.full(n, state.charge + 16),
        np.minimum(adj[:, z == 1].sum(1), 16),
    ]
    dimensions = [119, 33, 33, 33, 33, 17]
    fnode = np.concatenate([np.eye(w, dtype=np.float32)[v] for w, v in zip(dimensions, feature_ids)], 1)
    ij = np.argwhere(adj)
    c = state.covalent[ij[:, 0], ij[:, 1]]
    d = state.directional[ij[:, 0], ij[:, 1]]
    rev = state.directional[ij[:, 1], ij[:, 0]]
    fe = np.concatenate(
        [np.eye(5, dtype=np.float32)[c], np.eye(9, dtype=np.float32)[d], np.eye(9, dtype=np.float32)[rev]], 1
    )
    dist = shortest_path(adj, directed=False, unweighted=True)
    distances = np.where(np.isinf(dist), 10, np.minimum(dist, 9)).astype(np.int64)
    incoming = [[] for _ in range(n)]
    for k, (a, b) in enumerate(ij):
        incoming[b].append(k)
    bgraph = [[k for k in incoming[a] if ij[k, 0] != b] for a, b in ij]
    return dict(
        fnode=fnode, edges=ij.astype(np.int64), fe=fe, incoming=incoming, bgraph=bgraph, distances=distances
    )


def collate(rows, device):
    b = len(rows)
    n = max(len(r["graph"]["fnode"]) for r in rows)
    l = max(len(r["target"]) for r in rows) + 1
    fn = [np.zeros((1, NODE_DIM), np.float32)]
    fe = [np.zeros((1, EDGE_DIM), np.float32)]
    src = [0]
    agraph = [[]]
    bgraph = [[]]
    offsets = []
    no = 1
    eo = 1
    masks = np.zeros((b, n), bool)
    dists = np.full((b, n, n), 11, np.int64)
    target = np.zeros((b, l), np.int64)
    for i, r in enumerate(rows):
        g = r["graph"]
        m = len(g["fnode"])
        offsets.append((no, m))
        fn.append(g["fnode"])
        fe.append(g["fe"])
        src.extend((g["edges"][:, 0] + no).tolist())
        agraph.extend([[k + eo for k in v] for v in g["incoming"]])
        bgraph.extend([[k + eo for k in v] for v in g["bgraph"]])
        masks[i, :m] = True
        dists[i, :m, :m] = g["distances"]
        target[i, : len(r["target"]) + 1] = r["target"] + [VOCAB[EOS]]
        no += m
        eo += len(g["fe"])

    def pad_lists(xs):
        out = np.zeros((len(xs), max(1, max(map(len, xs)))), np.int64)
        for i, x in enumerate(xs):
            out[i, : len(x)] = x
        return torch.as_tensor(out, device=device)

    return dict(
        fnode=torch.as_tensor(np.concatenate(fn), device=device),
        fe=torch.as_tensor(np.concatenate(fe), device=device),
        src=torch.tensor(src, device=device),
        agraph=pad_lists(agraph),
        bgraph=pad_lists(bgraph),
        offsets=offsets,
        mask=torch.as_tensor(masks, device=device),
        distances=torch.as_tensor(dists, device=device),
        target=torch.as_tensor(target, device=device),
    )
