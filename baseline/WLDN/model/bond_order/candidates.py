"""Original connected edit combinations (top 16, at most 5 changed pairs).
Only ordinary covalent bond orders consume the organic valence budget.
"""

import hashlib
import itertools
import pickle
from functools import lru_cache
from multiprocessing import Pool

import igraph as ig
import numpy as np
from numba import njit
from .data import OUT, dense, invert


@lru_cache(None)
def combos(n):
    return [
        np.asarray(list(itertools.combinations(range(n), k)), dtype=np.int16) for k in range(1, min(n, 5) + 1)
    ]


@njit(cache=True)
def accept_combos(combinations, ed, overlap, delta, free, parity):
    keep = np.zeros(len(combinations), np.bool_)
    for row in range(len(combinations)):
        ix = combinations[row]
        k = len(ix)
        connected = 1
        for step in range(k):
            for a in range(k):
                if connected & (1 << a):
                    for b in range(k):
                        if overlap[ix[a], ix[b]]:
                            connected |= 1 << b
        if connected != (1 << k) - 1:
            continue
        ok = True
        for a in range(k):
            x = ix[a]
            for b in range(a):
                y = ix[b]
                if ed[x, 0] == ed[y, 0] and ed[x, 1] == ed[y, 1]:
                    ok = False
            for end in range(2):
                atom = ed[x, end]
                rem = free[atom]
                par = -1
                for b in range(k):
                    y = ix[b]
                    for t in range(2):
                        if ed[y, t] == atom:
                            rem += delta[y, t]
                            if parity[y, t] >= 0:
                                if par >= 0 and par != parity[y, t]:
                                    ok = False
                                par = parity[y, t]
                if rem < 0 or (par >= 0 and rem % 4 != 2 * par):
                    ok = False
        keep[row] = ok
    return keep


def enumerate_configs(r, edit, limit):
    z, _, _, arom, q = r["atom"].T
    src = dense(len(z), r["source"])
    cov = src // 100
    free = abs(q) + (np.isin(z, (7, 15)) * (1 - q))
    free[r["metal"]] = 1000
    delta = np.zeros((len(edit), 2), int)
    par = np.full_like(delta, -1)
    for idx, (i, j, t) in enumerate(edit):
        old = cov[i, j]
        order = t // 100
        for side, (a, b) in enumerate(((i, j), (j, i))):
            cost = order
            if order == 2:
                if (
                    z[b] == 8
                    and z[a] == 6
                    and arom[a]
                    and np.any((cov[a] > 0) & (z == 7) & (r["atom"][:, 1] == 2))
                ):
                    cost = 1
                if (z[b] == 8 and z[a] in (15, 16)) or (z[b] in (7, 6) and z[a] == 15):
                    cost = 0
                    par[idx, side] = int(z[a] == 15)
            # Half-bond units exactly represent aromatic order 1.5.
            delta[idx, side] = (3 if old == 4 else 2 * old) - (3 if cost == 4 else 2 * cost)
    ends = edit[:, :2]
    overlap = (ends[:, None, :, None] == ends[None, :, None, :]).any(axis=(2, 3))
    arrays = []
    for sets in combos(len(edit)):
        keep = accept_combos(sets, edit, overlap, delta, 2 * free, par)
        arrays.extend(list(sets[keep]))
        if limit and len(arrays) >= limit:
            return arrays[:limit]
    return arrays


def graph_key(z, edges):
    """Exact canonical labeled product graph; colored gadgets preserve direction."""
    colors = list(map(int, z))
    links = []
    for i, j, c in edges:
        a = len(colors)
        rev = int(invert(c))
        colors.append(1000 + int(c))
        links.append((int(i), a))
        if rev != c:
            colors.append(1000 + rev)
            links.append((a, a + 1))
            a += 1
        links.append((int(j), a))
    g = ig.Graph(n=len(colors), edges=links)
    g.vs["color"] = colors
    perm = g.canonical_permutation(color=colors)
    h = g.permute_vertices(perm)
    e = np.asarray(sorted(tuple(sorted(x)) for x in h.get_edgelist()), dtype="<i4").reshape(-1, 2)
    # Use exact canonical bytes for equality, independent of mapping.
    return (np.asarray(h.vs["color"], dtype="<i2").tobytes(), e.tobytes())


def modify(r, edits):
    edges = {(int(i), int(j)): int(c) for i, j, c in r["source"]}
    for i, j, c in edits:
        if c:
            edges[int(i), int(j)] = int(c)
        else:
            edges.pop((int(i), int(j)), None)
    return np.array([(i, j, c) for (i, j), c in edges.items()], dtype=np.int16).reshape(-1, 3)


def build_one(item):
    r, (edit, scores) = item
    training = r["split"] == "train"
    comb = enumerate_configs(r, edit, None if training else 1500)
    packed = []
    priors = []
    if training:
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(r["id"].encode()).digest()[:8], "little"))
        rng.shuffle(comb)
        key = graph_key(r["z"], r["target"])
        seen = {key}
        gold = {tuple(x) for x in r["gold"]}
        gold_score = 0.0
        for ix in comb:
            if {tuple(x) for x in edit[ix]} == gold:
                gold_score = float(scores[ix].sum())
                break
        packed.append(r["gold"])
        priors.append(gold_score)
        for ix in comb:
            changes = edit[ix]
            candidate = graph_key(r["z"], modify(r, changes))
            if candidate in seen:
                continue
            seen.add(candidate)
            packed.append(changes)
            priors.append(float(scores[ix].sum()))
            if len(packed) >= 150:
                break
    else:
        for ix in comb:
            packed.append(edit[ix])
            priors.append(float(scores[ix].sum()))
    return r["id"], (packed, np.asarray(priors, np.float32))


def build_banks(rows, proposals, destination):
    with Pool(24) as pool:
        banks = dict(pool.imap_unordered(build_one, ((r, proposals[r["id"]]) for r in rows), chunksize=5))
    with destination.open("wb") as f:
        pickle.dump(banks, f, protocol=5)
    for sp in sorted({r["split"] for r in rows}):
        n = [len(banks[r["id"]][0]) for r in rows if r["split"] == sp]
        print(
            sp, "pairs", len(n), "mean candidates", np.mean(n), "max", max(n), "empty", n.count(0), flush=True
        )
    return banks
