"""Complete donation units. D is a typed, uncounted expansion, never an electron source.
The grammar matches the retained-5061 audit, including non-TM acceptors.
"""

from dataclasses import dataclass
from collections import Counter
import numpy as np
from AlphaTMC.model.runtime.constants import TM_SET


@dataclass(frozen=True, order=True)
class DonationUnit:
    kind: str
    donors: tuple[int, ...]
    acceptor: int

    @property
    def resource(self):
        return (self.kind if len(self.donors) == 2 else "atom", *self.donors)

    def entries(self):
        return [(i, self.acceptor, 2 if len(self.donors) == 1 else 1) for i in self.donors]


def iter_unit_domain(source, selected):
    """R-only domain, includes NEW donor bonds and any acceptor/component.

    Selection restricts changes, never the identity of an eligible element.
    All-True selection is complete for the audited grammar. This generator is
    lazy: large domains need not be materialized for dataset representability.
    """
    selected = np.asarray(selected)
    if selected.shape != (source.n_atoms,) or selected.dtype != np.bool_:
        raise ValueError("boolean atom support required")
    n = source.n_atoms
    metal = [z in TM_SET for z in source.symbols]

    def relation(i, a):
        return i != a and (source.directional[i, a] > 0 or (selected[i] and selected[a]))

    for i in range(n):
        if source.symbols[i] == "H":
            continue
        for a in range(n):
            if relation(i, a) and not (metal[i] and metal[a]):
                yield DonationUnit("Z" if metal[i] else "LP", (i,), a)
    for i in range(n):
        if metal[i]:
            continue
        for j in range(i + 1, n):
            if metal[j]:
                continue
            xh = "H" in (source.symbols[i], source.symbols[j])
            kind = "sigma_XH" if xh else "pi"
            c = source.covalent[i, j]
            if not ((selected[i] and selected[j]) or (c == 1 if xh else c >= 2)):
                continue
            for a in range(n):
                if relation(i, a) and relation(j, a):
                    yield DonationUnit(kind, (i, j), a)


def expand_units(n, units, counts):
    counts = np.asarray(counts)
    if counts.shape != (len(units),) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError("Nonnegative integer multiplicities required")
    d = np.zeros((n, n), dtype=np.int64)
    for u, k in zip(units, counts):
        for i, a, w in u.entries():
            d[i, a] += int(k) * w
    return d


def unit_in_domain(source, selected, u):
    """O(1) membership equivalent to iter_unit_domain, without enumerating triples."""
    if len(set((*u.donors, u.acceptor))) != len(u.donors) + 1:
        return False
    if any(i < 0 or i >= source.n_atoms for i in (*u.donors, u.acceptor)):
        return False
    if not all(
        source.directional[i, u.acceptor] > 0 or (selected[i] and selected[u.acceptor]) for i in u.donors
    ):
        return False
    if len(u.donors) == 1:
        z = source.symbols[u.donors[0]]
        return (u.kind == "Z" and z in TM_SET and source.symbols[u.acceptor] not in TM_SET) or (
            u.kind == "LP" and z not in TM_SET and z != "H"
        )
    if len(u.donors) != 2:
        return False
    i, j = u.donors
    if i >= j or any(source.symbols[x] in TM_SET for x in (i, j)):
        return False
    xh = "H" in (source.symbols[i], source.symbols[j])
    return u.kind == ("sigma_XH" if xh else "pi") and (
        bool(selected[i] and selected[j])
        or (source.covalent[i, j] == 1 if xh else source.covalent[i, j] >= 2)
    )


def validate_unit_cover(state, units, counts):
    """Independently verify exact D reconstruction, kind and shared capacity."""
    if not np.array_equal(expand_units(state.n_atoms, units, counts), state.directional):
        raise ValueError("D does not equal full-unit expansion")
    usage = Counter()
    for u, k in zip(units, counts):
        if not k:
            continue
        if len(set((*u.donors, u.acceptor))) != len(u.donors) + 1:
            raise ValueError("Repeated unit atom")
        if u.kind in ("LP", "Z"):
            (i,) = u.donors
            if u.kind == "LP" and (state.symbols[i] in TM_SET or state.symbols[i] == "H"):
                raise ValueError("Invalid LP donor")
            if u.kind == "Z" and (state.symbols[i] not in TM_SET or state.symbols[u.acceptor] in TM_SET):
                raise ValueError("Invalid Z unit")
        elif u.kind in ("pi", "sigma_XH"):
            i, j = u.donors
            if any(state.symbols[x] in TM_SET for x in u.donors):
                raise ValueError("Metal bond donor outside grammar")
            if u.kind == "pi" and ("H" in (state.symbols[i], state.symbols[j]) or state.covalent[i, j] < 2):
                raise ValueError("Pi unit needs multiple bond")
            if u.kind == "sigma_XH" and (
                "H" not in (state.symbols[i], state.symbols[j]) or state.covalent[i, j] != 1
            ):
                raise ValueError("Sigma unit needs X-H single bond")
        else:
            raise ValueError("Unknown unit")
        usage[u.resource] += int(k)
    for r, k in usage.items():
        cap = (
            state.diagonal[r[1]] // 2
            if r[0] == "atom"
            else state.covalent[r[1], r[2]] - 1
            if r[0] == "pi"
            else 1
        )
        if k > cap:
            raise ValueError("Source electron pair reused/exhausted")
    state.validate()
    return True


def decompose_units(state):
    # Existing exact-cover implementation is moved into this module below.
    sol = solve_units(state)
    if not sol["passed"] or sol["timeout"]:
        raise ValueError("No complete donation-unit cover")
    counts = Counter(
        DonationUnit(x["kind"], tuple(i - 1 for i in x["donors_1based"]), x["acceptor_1based"] - 1)
        for x in sol["units"]
    )
    units = sorted(counts)
    values = np.array([counts[u] for u in units], dtype=np.int64)
    validate_unit_cover(state, units, values)
    return units, values


def solve_units(state, *, core_only=False, capacity=True, node_limit=200000):
    """Exact integer cover with globally shared source-electron capacities.

    LP: non-TM, non-H donor, consumes one of floor(d_i/2) pairs.
    pi: non-TM bonded pair, consumes one of C_ij-1 pi pairs.
    sigma: a non-TM X-H bond with C_ij=1, consumes its one sigma pair.
    Z: TM donor -> non-TM acceptor, consumes one of floor(d_M/2) pairs.
    Source resources are shared across ALL acceptors, not per metal.
    For full-matrix diagnostics the same incoming unit grammar allows a
    non-TM Lewis acceptor; these instances are explicitly tagged extensions.
    """
    n = state.n_atoms
    entries = [
        (int(i), int(j), int(state.directional[i, j]))
        for i, j in np.argwhere(state.directional > 0)
        if not core_only or state.symbols[i] in TM_SET or state.symbols[j] in TM_SET
    ]
    keys = {(i, j): k for k, (i, j, v) in enumerate(entries)}
    target = tuple(v for i, j, v in entries)
    resources = {}
    units = []

    def add(kind, donors, acceptor, weights, key, cap):
        resources[key] = cap
        units.append(
            dict(
                kind=kind,
                donors=list(donors),
                acceptor=acceptor,
                entries=[(keys[(i, acceptor)], w) for i, w in zip(donors, weights)],
                resource=key,
                extended_acceptor=kind != "Z" and state.symbols[acceptor] not in TM_SET,
            )
        )

    for i, j, v in entries:
        if v < 2:
            continue
        if state.symbols[i] in TM_SET:
            if state.symbols[j] not in TM_SET:
                add("Z", (i,), j, (2,), ("atom", i), int(state.diagonal[i] // 2))
        elif state.symbols[i] != "H":
            add("LP", (i,), j, (2,), ("atom", i), int(state.diagonal[i] // 2))
    acceptors = sorted({j for i, j, v in entries})
    for acceptor in acceptors:
        donors = sorted(i for i, j, v in entries if j == acceptor and state.symbols[i] not in TM_SET)
        for p, i in enumerate(donors):
            for j in donors[p + 1 :]:
                order = int(state.covalent[i, j])
                if order >= 2 and state.symbols[i] != "H" and state.symbols[j] != "H":
                    add("pi", (i, j), acceptor, (1, 1), ("pi", i, j), order - 1)
                if order == 1 and ("H" in (state.symbols[i], state.symbols[j])):
                    add("sigma_XH", (i, j), acceptor, (1, 1), ("sigma", i, j), 1)
    reskeys = sorted(resources, key=repr)
    resindex = {key: k for k, key in enumerate(reskeys)}
    caps = tuple(resources[k] if capacity else sum(target) for k in reskeys)
    for u in units:
        u["resource_index"] = resindex[u["resource"]]
    cover = [[] for _ in entries]
    for k, u in enumerate(units):
        for e, w in u["entries"]:
            cover[e].append(k)
    visited = set()
    calls = 0
    solution = None

    def search(rem, available, path):
        nonlocal calls, solution
        calls += 1
        if calls > node_limit:
            raise TimeoutError("exact_cover_node_limit")
        if not any(rem):
            solution = path
            return True
        signature = (rem, available)
        if signature in visited:
            return False
        visited.add(signature)
        choices = None
        for e, v in enumerate(rem):
            if not v:
                continue
            legal = [
                k
                for k in cover[e]
                if available[units[k]["resource_index"]] > 0
                and all(rem[q] >= w for q, w in units[k]["entries"])
            ]
            if not legal:
                return False
            if choices is None or len(legal) < len(choices):
                choices = legal
        for k in choices:
            u = units[k]
            r = list(rem)
            a = list(available)
            for e, w in u["entries"]:
                r[e] -= w
            a[u["resource_index"]] -= 1
            if search(tuple(r), tuple(a), path + [k]):
                return True
        return False

    timeout = False
    try:
        passed = search(target, caps, [])
    except TimeoutError:
        passed = False
        timeout = True
    uncovered = []
    for e, (i, j, v) in enumerate(entries):
        eligible = [units[k] for k in cover[e] if caps[units[k]["resource_index"]] > 0]
        if not eligible:
            if state.symbols[i] == "H":
                reason = "H_has_no_complete_XH_sigma_partner"
            elif v % 2:
                reason = "odd_entry_has_no_pi_or_sigma_pair"
            elif state.symbols[i] in TM_SET:
                reason = "metal_source_pair_budget_or_direction_unsupported"
            else:
                reason = "no_source_lone_pair_or_bond_pair_budget"
            uncovered.append(
                dict(
                    donor=i + 1,
                    acceptor=j + 1,
                    donor_element=state.symbols[i],
                    acceptor_element=state.symbols[j],
                    value=v,
                    diagonal=int(state.diagonal[i]),
                    reason=reason,
                    covalent_neighbors=[
                        dict(
                            atom=int(k) + 1,
                            element=state.symbols[k],
                            order=int(state.covalent[i, k]),
                            donation_to_same_acceptor=int(state.directional[k, j]),
                        )
                        for k in np.flatnonzero(state.covalent[i])
                    ],
                )
            )
    selected = []
    if passed:
        reconstructed = np.zeros_like(state.directional)
        used = Counter()
        for k in solution:
            u = units[k]
            used[u["resource"]] += 1
            for e, w in u["entries"]:
                i, j, _ = entries[e]
                reconstructed[i, j] += w
            selected.append(
                dict(
                    kind=u["kind"],
                    donors_1based=[i + 1 for i in u["donors"]],
                    acceptor_1based=u["acceptor"] + 1,
                    extended_acceptor=u["extended_acceptor"],
                    source_resource=list(u["resource"]),
                )
            )
        expected = np.zeros_like(state.directional)
        for i, j, v in entries:
            expected[i, j] = v
        assert np.array_equal(reconstructed, expected)
        assert not capacity or all(v <= resources[k] for k, v in used.items())
    return dict(
        passed=passed,
        timeout=timeout,
        search_nodes=calls,
        entry_count=len(entries),
        donation_entry_sum=sum(target),
        units=selected,
        uncovered_entries=uncovered,
        failure="search_limit"
        if timeout
        else None
        if passed
        else "uncoverable_entries"
        if uncovered
        else "joint_parity_or_shared_resource_conflict",
    )
