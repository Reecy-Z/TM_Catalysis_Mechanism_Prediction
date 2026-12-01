"""Ring-domain rules from TMC-LewisGen. See licenses/TMC-LewisGen.txt."""

from collections import defaultdict

VALENCE = {
    "H": 1,
    "He": 2,
    "Li": 1,
    "Be": 2,
    "B": 3,
    "C": 4,
    "N": 5,
    "O": 6,
    "F": 7,
    "Ne": 8,
    "Na": 1,
    "Mg": 2,
    "Al": 3,
    "Si": 4,
    "P": 5,
    "S": 6,
    "Cl": 7,
    "Ar": 8,
    "K": 1,
    "Ca": 2,
    "Ga": 3,
    "Ge": 4,
    "As": 5,
    "Se": 6,
    "Br": 7,
    "Kr": 8,
    "Rb": 1,
    "Sr": 2,
    "In": 3,
    "Sn": 4,
    "Sb": 5,
    "Te": 6,
    "I": 7,
    "Xe": 8,
    "Cs": 1,
    "Ba": 2,
    "Tl": 3,
    "Pb": 4,
    "Bi": 5,
    # TM: d+s electrons of neutral ground-state atom
    "Sc": 3,
    "Ti": 4,
    "V": 5,
    "Cr": 6,
    "Mn": 7,
    "Fe": 8,
    "Co": 9,
    "Ni": 10,
    "Cu": 11,
    "Zn": 12,
    "Y": 3,
    "Zr": 4,
    "Nb": 5,
    "Mo": 6,
    "Tc": 7,
    "Ru": 8,
    "Rh": 9,
    "Pd": 10,
    "Ag": 11,
    "Cd": 12,
    "Hf": 4,
    "Ta": 5,
    "W": 6,
    "Re": 7,
    "Os": 8,
    "Ir": 9,
    "Pt": 10,
    "Au": 11,
    "Hg": 12,
    "La": 3,
    "Ce": 4,
    "Pr": 5,
    "Nd": 6,
    "Pm": 7,
    "Sm": 8,
    "Eu": 9,
    "Gd": 10,
    "Tb": 11,
    "Dy": 12,
    "Ho": 13,
    "Er": 14,
    "Tm": 15,
    "Yb": 16,
    "Lu": 17,
}


def _fused_groups(rings):
    """Group rings that share an edge (>=2 common atoms)."""
    rings = list(rings)
    if not rings:
        return []
    parent = list(range(len(rings)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(rings[i] & rings[j]) >= 2:
                union(i, j)

    g = defaultdict(list)
    for i in range(len(rings)):
        g[find(i)].append(i)
    groups = []
    for idxs in g.values():
        s = set()
        for k in idxs:
            s |= set(rings[k])
        groups.append(tuple(sorted(s)))
    return groups


def _minimal_rings(rings):
    """
    Keep only smallest rings in an inclusion sense:
    drop any ring that strictly contains another ring.
    """
    rings = [frozenset(r) for r in rings]
    out = []
    for r in rings:
        has_strict_subset = any((s < r) for s in rings if s is not r)
        if not has_strict_subset:
            out.append(r)
    # de-dup preserve stable order by (size, atoms)
    uniq = {}
    for r in sorted(out, key=lambda x: (len(x), tuple(sorted(x)))):
        uniq[r] = None
    return list(uniq.keys())
